"""
app.py
------
Streamlit front-end for the Smart Chatbot project.

Responsibilities:
- Render a professional chat UI (message bubbles, input box, sidebar).
- Manage conversation memory via st.session_state so history persists
  across reruns within a browser session.
- Stream assistant responses live using st.write_stream.
- Display token usage / cost tracking discretely in the sidebar.
- Surface chatbot errors as clean UI alerts instead of raw stack traces.
"""

import streamlit as st

from config import load_settings
from chatbot import SmartChatbot, ChatMessage, ChatbotError

# ---------------------------------------------------------------------------
# Approximate pricing (USD per 1M tokens) — update to match your model.
# Shown only as a rough, discrete cost estimate; not billing-accurate.
# ---------------------------------------------------------------------------
PRICING_PER_MILLION = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
}
DEFAULT_PRICING = {"input": 0.15, "output": 0.60}  # fallback if model not listed


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Rough session cost estimate based on static pricing table above."""
    rates = PRICING_PER_MILLION.get(model, DEFAULT_PRICING)
    cost = (prompt_tokens / 1_000_000) * rates["input"]
    cost += (completion_tokens / 1_000_000) * rates["output"]
    return cost


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TechPilot | Smart IT Assistant",
    page_icon="🛠️",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Initialization (runs once per session, cached in session_state)
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Set up session_state keys the first time a user visits."""
    if "settings_error" in st.session_state:
        return  # already attempted init this session

    if "messages" not in st.session_state:
        st.session_state.messages: list[ChatMessage] = []

    if "chatbot" not in st.session_state:
        try:
            settings = load_settings()
            st.session_state.chatbot = SmartChatbot(settings)
            st.session_state.settings_error = None
        except EnvironmentError as exc:
            st.session_state.chatbot = None
            st.session_state.settings_error = str(exc)


init_session_state()


# ---------------------------------------------------------------------------
# Sidebar: branding, controls, token/cost tracking
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛠️ TechPilot")
    st.caption("AI-powered IT Support Assistant")
    st.divider()

    if st.session_state.get("chatbot") is not None:
        st.markdown(f"**Model:** `{st.session_state.chatbot.settings.model}`")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        if st.session_state.get("chatbot") is not None:
            st.session_state.chatbot.token_usage = st.session_state.chatbot.token_usage.__class__()
        st.rerun()

    st.divider()

    # --- Discrete token & cost tracking panel ---
    with st.expander("📊 Token & Cost Usage", expanded=False):
        bot = st.session_state.get("chatbot")
        if bot is None:
            st.caption("Not available — chatbot not initialized.")
        else:
            usage = bot.token_usage
            st.markdown("**Last message**")
            st.text(
                f"Prompt:     {usage.last_prompt_tokens:>6}\n"
                f"Completion: {usage.last_completion_tokens:>6}\n"
                f"Total:      {usage.last_total_tokens:>6}"
            )
            st.markdown("**Session total**")
            st.text(
                f"Prompt:     {usage.session_prompt_tokens:>6}\n"
                f"Completion: {usage.session_completion_tokens:>6}\n"
                f"Total:      {usage.session_total_tokens:>6}"
            )
            est_cost = estimate_cost_usd(
                bot.settings.model,
                usage.session_prompt_tokens,
                usage.session_completion_tokens,
            )
            st.markdown(f"**Est. session cost:** ${est_cost:.5f}")
            st.caption("Estimate only — verify against your OpenAI billing dashboard.")

    st.divider()
    st.caption(
        "Portfolio project demonstrating OpenAI API integration, prompt "
        "engineering, and modular Python architecture."
    )


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.title("🛠️ TechPilot — IT Support & AI Assistant")
st.caption(
    "Ask me about troubleshooting, software, networking, cloud tools, or "
    "general AI/programming questions."
)

# Hard stop if configuration failed (e.g. missing API key) — show a clear
# setup instruction instead of letting the app crash on first message.
if st.session_state.get("settings_error"):
    st.error(
        "⚠️ Configuration error: "
        f"{st.session_state.settings_error}\n\n"
        "Create a `.env` file in the project root (see `.env.example`) "
        "with a valid `OPENAI_API_KEY`, then restart the app."
    )
    st.stop()

# Render existing conversation history.
for msg in st.session_state.messages:
    avatar = "🧑‍💻" if msg.role == "user" else "🛠️"
    with st.chat_message(msg.role, avatar=avatar):
        st.markdown(msg.content)

# Chat input box (pinned to bottom by Streamlit automatically).
user_prompt = st.chat_input("Describe your issue or ask a question...")

if user_prompt:
    # 1. Display and store the user's message immediately.
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_prompt)
    st.session_state.messages.append(ChatMessage(role="user", content=user_prompt))

    # 2. Stream the assistant's reply.
    with st.chat_message("assistant", avatar="🛠️"):
        try:
            stream = st.session_state.chatbot.stream_response(
                history=st.session_state.messages[:-1],  # exclude the just-added user turn
                new_user_message=user_prompt,
            )
            full_reply = st.write_stream(stream)
        except ChatbotError as err:
            st.error(f"⚠️ {err.user_message}")
            full_reply = None
        except Exception as err:  # final safety net for truly unexpected issues
            st.error("⚠️ An unexpected error occurred. Please try again.")
            full_reply = None

    # 3. Persist the assistant's reply to memory only if it succeeded.
    if full_reply:
        st.session_state.messages.append(ChatMessage(role="assistant", content=full_reply))
