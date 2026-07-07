"""
chatbot.py
----------
Core chatbot engine. Wraps the official OpenAI SDK and exposes a clean
interface for the Streamlit UI layer (app.py) to consume.

Responsibilities:
- Initialize and hold the OpenAI client.
- Build the messages array (system prompt + trimmed history + new turn).
- Call the Chat Completions API with streaming.
- Track token usage (prompt / completion / total) per call and cumulatively.
- Handle API errors gracefully (auth, rate limit, timeout, connection, generic).
- Retry transient failures (rate limits / timeouts) with exponential backoff.
"""

from dataclasses import dataclass, field
from typing import Generator, Optional

from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
    APIStatusError,
    APIError,
)
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
    retry_if_exception_type,
)

from config import Settings, SYSTEM_PROMPT


@dataclass
class TokenUsage:
    """Tracks token consumption for a single call and running session totals."""

    last_prompt_tokens: int = 0
    last_completion_tokens: int = 0
    last_total_tokens: int = 0

    session_prompt_tokens: int = 0
    session_completion_tokens: int = 0
    session_total_tokens: int = 0

    def update(self, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> None:
        """Record a new API call's usage and add it to session running totals."""
        self.last_prompt_tokens = prompt_tokens
        self.last_completion_tokens = completion_tokens
        self.last_total_tokens = total_tokens

        self.session_prompt_tokens += prompt_tokens
        self.session_completion_tokens += completion_tokens
        self.session_total_tokens += total_tokens


class ChatbotError(Exception):
    """
    Custom exception wrapping any failure from the chatbot layer into a
    single, user-friendly type. The UI layer only needs to catch this one
    exception class and display `.user_message`.
    """

    def __init__(self, user_message: str, technical_detail: Optional[str] = None):
        super().__init__(user_message)
        self.user_message = user_message
        self.technical_detail = technical_detail or user_message


@dataclass
class ChatMessage:
    """Simple structured representation of a single chat turn."""

    role: str  # "user" | "assistant" | "system"
    content: str


class SmartChatbot:
    """
    High-level chatbot engine. One instance is created per Streamlit session
    and reused across turns (see app.py's use of st.session_state).
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.token_usage = TokenUsage()

        # The OpenAI client picks up the API key explicitly (not implicitly
        # from env) so we control exactly where the credential comes from.
        try:
            self.client = OpenAI(api_key=settings.api_key)
        except Exception as exc:  # SDK-level init rarely fails, but guard anyway.
            raise ChatbotError(
                "Failed to initialize the AI client. Please check your API key configuration.",
                technical_detail=str(exc),
            ) from exc

    # ------------------------------------------------------------------
    # Message construction
    # ------------------------------------------------------------------

    def _build_messages(self, history: list[ChatMessage], new_user_message: str) -> list[dict]:
        """
        Construct the messages array sent to the API:
        [system prompt] + [trimmed conversation history] + [new user turn]

        History is trimmed to the last N turns (configurable) to keep
        request size and cost bounded for long-running sessions.
        """
        trimmed_history = history[-(self.settings.max_history_turns * 2):]

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend({"role": m.role, "content": m.content} for m in trimmed_history)
        messages.append({"role": "user", "content": new_user_message})
        return messages

    # ------------------------------------------------------------------
    # Error translation
    # ------------------------------------------------------------------

    def _translate_error(self, exc: Exception) -> ChatbotError:
        """
        Map low-level OpenAI SDK exceptions to friendly, actionable messages
        without leaking sensitive technical details to the end user.
        """
        if isinstance(exc, AuthenticationError):
            return ChatbotError(
                "Authentication failed. Your OpenAI API key appears to be invalid, "
                "expired, or missing. Please check your .env file.",
                technical_detail=str(exc),
            )
        if isinstance(exc, RateLimitError):
            return ChatbotError(
                "The assistant is receiving too many requests right now "
                "(rate limit reached). Please wait a moment and try again.",
                technical_detail=str(exc),
            )
        if isinstance(exc, APITimeoutError):
            return ChatbotError(
                "The request to the AI service timed out. Please check your "
                "network connection and try again.",
                technical_detail=str(exc),
            )
        if isinstance(exc, APIConnectionError):
            return ChatbotError(
                "Could not connect to the AI service. Please check your "
                "internet connection and try again.",
                technical_detail=str(exc),
            )
        if isinstance(exc, APIStatusError):
            return ChatbotError(
                f"The AI service returned an error (status {exc.status_code}). "
                "Please try again in a moment.",
                technical_detail=str(exc),
            )
        if isinstance(exc, APIError):
            return ChatbotError(
                "An unexpected error occurred while talking to the AI service.",
                technical_detail=str(exc),
            )
        return ChatbotError(
            "An unexpected error occurred. Please try again.",
            technical_detail=str(exc),
        )

    # ------------------------------------------------------------------
    # Public API: non-streaming call
    # ------------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
        wait=wait_random_exponential(min=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _call_api(self, messages: list[dict], stream: bool):
        """
        Thin wrapper around client.chat.completions.create with retry logic
        for transient failures (rate limits, timeouts, connection drops).
        Auth errors and bad requests are NOT retried since retrying won't help.
        """
        return self.client.chat.completions.create(
            model=self.settings.model,
            messages=messages,
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
            stream=stream,
            stream_options={"include_usage": True} if stream else None,
        )

    def get_response(self, history: list[ChatMessage], new_user_message: str) -> str:
        """
        Send a full (non-streaming) request and return the assistant's reply.
        Updates self.token_usage from response.usage before returning.
        """
        messages = self._build_messages(history, new_user_message)
        try:
            response = self._call_api(messages, stream=False)
        except Exception as exc:
            raise self._translate_error(exc) from exc

        usage = response.usage
        if usage is not None:
            self.token_usage.update(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )

        return response.choices[0].message.content or ""

    # ------------------------------------------------------------------
    # Public API: streaming call
    # ------------------------------------------------------------------

    def stream_response(
        self, history: list[ChatMessage], new_user_message: str
    ) -> Generator[str, None, None]:
        """
        Generator that yields the assistant's reply incrementally (token by
        token / chunk by chunk) for a responsive, "typing" UI effect in
        Streamlit via st.write_stream.

        Token usage arrives in the FINAL chunk when stream_options={"include_usage": True}
        is set, so we capture it as the last step before the generator ends.
        """
        messages = self._build_messages(history, new_user_message)
        try:
            stream = self._call_api(messages, stream=True)
        except Exception as exc:
            raise self._translate_error(exc) from exc

        try:
            for chunk in stream:
                # Usage-only chunks have an empty choices list.
                if chunk.usage is not None:
                    self.token_usage.update(
                        prompt_tokens=chunk.usage.prompt_tokens,
                        completion_tokens=chunk.usage.completion_tokens,
                        total_tokens=chunk.usage.total_tokens,
                    )
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        yield delta.content
        except Exception as exc:
            # Mid-stream failures (dropped connection, etc.) still need
            # translation into a friendly message for the UI to display.
            raise self._translate_error(exc) from exc
