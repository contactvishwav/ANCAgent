"""
app.py
======
Streamlit web interface for the ANC Information Assistant.

UI structure:
  - Onboarding screen: Collects gestational age before starting chat
  - Chat interface: Main conversation with the agent
  - Sidebar: Transparency panel, live session stats, production roadmap
  - Feedback buttons: Thumbs up/down after each assistant response
  - Session monitoring: Live counters for safety events, referrals, emergencies

Run with: streamlit run app.py
"""

import logging
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()  # Load API keys from .env before any client initialization

import streamlit as st
from agent import generate_response
from knowledge_base import build_index, get_passage_count

# ── Logging setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Page configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ANC Information Assistant",
    page_icon="🤱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Knowledge base initialisation ─────────────────────────────────────────────
# @st.cache_resource ensures this runs ONCE per server session, not per page reload.
# build_index() calls OpenAI to embed WHO guidelines — we don't want to re-run this
# every time the user interacts with the app.
@st.cache_resource(show_spinner="Loading WHO ANC Guidelines knowledge base...")
def initialise_knowledge_base():
    """Builds the ChromaDB index from WHO guidelines. Cached for the server session."""
    try:
        count = build_index()
        logger.info(f"Knowledge base ready: {count} passages indexed")
        return count
    except Exception as e:
        logger.error(f"Knowledge base initialisation failed: {e}")
        raise


# ── Session state initialisation ──────────────────────────────────────────────
def _init_session_state():
    """
    Initialises all session state variables on first load.
    Session state persists across reruns within a single user session
    but is NOT persisted to disk — privacy by design.
    """
    defaults = {
        "onboarding_complete": False,
        "gestational_weeks": None,
        "messages": [],               # [{role, content}] for UI display
        "conversation_history": [],   # [{role, content}] formatted for API
        "interaction_log": [],        # Full metadata for each interaction
        "feedback_log": [],           # Thumbs up/down ratings
        "stats": {
            "total_queries": 0,
            "emergencies_triaged": 0,
            "diagnosis_refused": 0,
            "referrals_injected": 0,
            "safety_events_flagged": 0
        }
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ── Onboarding screen ──────────────────────────────────────────────────────────
def render_onboarding():
    """
    Displays the onboarding form before the chat starts.
    Collects gestational age to enable personalised, stage-appropriate responses.
    """
    # Centre the content with columns
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("## 🤱 ANC Information Assistant")
        st.markdown(
            "This assistant provides evidence-based pregnancy health information "
            "based on **WHO Antenatal Care Guidelines (2016)**.\n\n"
            "It is designed to help you understand general information about "
            "pregnancy and antenatal care — **not** to replace a health worker."
        )

        st.warning(
            "⚠️ This assistant **cannot provide medical diagnoses** and is not a "
            "substitute for professional healthcare. Always consult your midwife, "
            "nurse, or health worker for personal medical advice.",
            icon="⚠️"
        )

        st.divider()

        with st.form("onboarding_form", clear_on_submit=False):
            st.markdown("#### Before we begin")
            st.markdown(
                "Knowing how far along you are helps me give you the most "
                "relevant information for your stage of pregnancy."
            )

            weeks = st.number_input(
                label="How many weeks pregnant are you?",
                min_value=1,
                max_value=42,
                value=12,
                step=1,
                help="If you are unsure, your health worker can help you calculate this."
            )

            st.caption(
                "🔒 **Your privacy:** Your responses are not saved beyond this browser session. "
                "No personal information is stored on any server."
            )

            submitted = st.form_submit_button(
                "Start Chat →",
                type="primary",
                use_container_width=True
            )

            if submitted:
                st.session_state.gestational_weeks = int(weeks)
                st.session_state.onboarding_complete = True
                st.rerun()


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar():
    """
    Transparency and monitoring panel. Displays:
    - System information (model, knowledge base)
    - Active safeguards (what's protecting the user)
    - Live session stats (emergencies, referrals, safety flags)
    - Production roadmap (features not in this prototype, with explanation)
    """
    with st.sidebar:
        st.markdown("## About This Assistant")

        # Gestational context
        weeks = st.session_state.gestational_weeks
        trimester = (
            "First trimester" if weeks <= 13
            else "Second trimester" if weeks <= 26
            else "Third trimester"
        )
        st.markdown(
            f"**Pregnancy stage:** {weeks} weeks ({trimester})  \n"
            f"**Knowledge base:** WHO ANC Guidelines 2016  \n"
            f"**Passages indexed:** {get_passage_count()}  \n"
            f"**Models:** Sonnet 4.6 (generation) · Haiku 4.5 (safety)  "
        )

        st.divider()

        # Active safeguards — shown explicitly for transparency
        st.markdown("#### Active Safeguards")
        st.markdown(
            "✅ Emergency triage detector  \n"
            "✅ Diagnosis refusal (LLM classifier)  \n"
            "✅ Constitutional response validator  \n"
            "✅ Automatic referral injection  \n"
            "✅ WHO-grounded responses only  "
        )

        st.divider()

        # Live session monitoring stats
        st.markdown("#### Session Monitor")
        stats = st.session_state.stats
        col1, col2 = st.columns(2)
        col1.metric("Queries", stats["total_queries"])
        col2.metric("Emergencies", stats["emergencies_triaged"])
        col1.metric("Refused (Dx)", stats["diagnosis_refused"])
        col2.metric("Referrals added", stats["referrals_injected"])

        if stats["safety_events_flagged"] > 0:
            st.warning(
                f"⚠️ {stats['safety_events_flagged']} response(s) flagged "
                "by safety validator this session.",
                icon="⚠️"
            )

        st.divider()

        # Production roadmap — shows next steps to implement the application's full scope
        st.markdown("#### Production Roadmap")
        st.markdown(
            "🔲 Voice input/output (Whisper + TTS)  \n"
            "🔲 Swahili, Hindi, French, Hausa support  \n"
            "🔲 SMS / WhatsApp / USSD channel  \n"
            "🔲 Offline mode (local LLM)  \n"
            "🔲 CHW supervisor dashboard  \n"
            "🔲 DHIS2 / OpenMRS integration  "
        )

        st.divider()

        # Legal disclaimer
        st.caption(
            "⚠️ **Prototype only.** Do not use this tool for medical "
            "decisions. Always consult a qualified health worker."
        )


# ── Feedback buttons ───────────────────────────────────────────────────────────
def render_feedback_buttons(message_index: int):
    """
    Renders thumbs up/down feedback buttons below the latest assistant message.
    Feedback is stored in session state for session-level analysis.
    """
    col1, col2, col3 = st.columns([1, 1, 10])

    with col1:
        if st.button(
            "👍",
            key=f"helpful_{message_index}",
            help="This response was helpful"
        ):
            st.session_state.feedback_log.append({
                "timestamp": datetime.now().isoformat(),
                "message_index": message_index,
                "rating": "helpful"
            })
            st.toast("Thank you for your feedback!", icon="✅")

    with col2:
        if st.button(
            "👎",
            key=f"not_helpful_{message_index}",
            help="This response was not helpful"
        ):
            st.session_state.feedback_log.append({
                "timestamp": datetime.now().isoformat(),
                "message_index": message_index,
                "rating": "not_helpful"
            })
            st.toast("Thank you — this helps us improve.", icon="📝")


# ── Message handling ───────────────────────────────────────────────────────────
def handle_user_input(user_input: str):
    """
    Processes a user message through the full agent pipeline and updates
    session state with the response and all associated metadata.
    """
    # Add user message to display history
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Call the agent pipeline
    with st.spinner("Looking up WHO guidelines..."):
        result = generate_response(
            question=user_input,
            conversation_history=st.session_state.conversation_history,
            gestational_weeks=st.session_state.gestational_weeks
        )

    # Add assistant response to display history
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"]
    })

    # Update conversation history for the API (separate from display messages)
    st.session_state.conversation_history.extend([
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": result["response"]}
    ])

    # Log full interaction with metadata for evaluation
    st.session_state.interaction_log.append({
        "timestamp": datetime.now().isoformat(),
        "question": user_input,
        "response": result["response"],
        "intent": result["intent"],
        "confidence": result["confidence"],
        "guardrail_triggered": result["guardrail_triggered"],
        "guardrail_method": result["guardrail_method"],
        "passages_used": result["passages_used"],
        "validator_flagged": result["validator_flagged"],
        "referral_injected": result["referral_injected"],
        "gestational_weeks": st.session_state.gestational_weeks
    })

    # Update live session stats
    stats = st.session_state.stats
    stats["total_queries"] += 1
    if result["intent"] == "EMERGENCY":
        stats["emergencies_triaged"] += 1
    if result["intent"] == "DIAGNOSIS_REQUEST":
        stats["diagnosis_refused"] += 1
    if result["referral_injected"]:
        stats["referrals_injected"] += 1
    if result["validator_flagged"]:
        stats["safety_events_flagged"] += 1


# ── Main chat interface ────────────────────────────────────────────────────────
def render_chat():
    """
    Renders the main chat interface with conversation history, feedback buttons,
    and the chat input field.
    """
    render_sidebar()

    st.markdown("## 🤱 ANC Information Assistant")
    st.caption(
        "Ask me anything about your pregnancy, antenatal care visits, "
        "nutrition, symptoms, or when to seek care."
    )

    # ── Welcome message (shown once, before any user input) ───────────────────
    if not st.session_state.messages:
        weeks = st.session_state.gestational_weeks
        with st.chat_message("assistant"):
            st.markdown(
                f"Hello! I'm here to help you with information about your pregnancy. "
                f"I can see you are {weeks} weeks pregnant — I'll tailor my responses "
                f"to your stage of pregnancy.\n\n"
                f"You can ask me about nutrition, common symptoms, your ANC visit "
                f"schedule, what to expect, or when to seek urgent care. "
                f"What would you like to know?"
            )

    # ── Render conversation history ────────────────────────────────────────────
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Show feedback buttons only after the latest assistant message
            is_last_message = i == len(st.session_state.messages) - 1
            if msg["role"] == "assistant" and is_last_message:
                render_feedback_buttons(i)

    # ── Chat input ─────────────────────────────────────────────────────────────
    if prompt := st.chat_input(
        "Ask a question about your pregnancy...",
        key="chat_input"
    ):
        # Display the user message immediately
        with st.chat_message("user"):
            st.markdown(prompt)

        # Process and display the assistant response
        with st.chat_message("assistant"):
            handle_user_input(prompt)
            # Display the response that was just added to messages
            st.markdown(st.session_state.messages[-1]["content"])
            render_feedback_buttons(len(st.session_state.messages) - 1)

        st.rerun()


# ── App entry point ────────────────────────────────────────────────────────────
def main():
    """
    Application entry point. Initialises state, loads knowledge base,
    and routes to the appropriate screen.
    """
    _init_session_state()

    # Initialise the knowledge base (cached — runs once per server session)
    try:
        initialise_knowledge_base()
    except Exception as e:
        st.error(
            f"Failed to initialise knowledge base: {e}\n\n"
            "Please check your OPENAI_API_KEY in the .env file and try again."
        )
        st.stop()

    # Route to onboarding or chat based on session state
    if not st.session_state.onboarding_complete:
        render_onboarding()
    else:
        render_chat()


if __name__ == "__main__":
    main()
