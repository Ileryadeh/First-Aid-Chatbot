"""Streamlit chat UI for the school first aid chatbot.

Run from the repo root:  streamlit run app.py
All routing (emergency filter, guard, retrieval, LLM) lives in src/pipeline.py;
this file only displays pipeline.answer()'s result dict.
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from src.llm import load_config as load_llm_config
from src.pipeline import KB_UNAVAILABLE_MESSAGE, OFFLINE_MESSAGE, answer, load_config
from src.retrieve import retrieve

logger = logging.getLogger(__name__)

BANNER_TITLE = "Call 911 (or 143 Red Cross PH) now"
OLLAMA_HINT = f"Start Ollama: `ollama serve`, then `ollama pull {load_llm_config()['model']}`"
UNEXPECTED_MESSAGE = (
    "Sorry, something went wrong. Please ask the school nurse or a teacher. "
    "In an emergency call 911 or 143."
)

ASSETS = Path(__file__).resolve().parent / "assets"
LOGO, AVATAR_IMG, USER_IMG = ASSETS / "logo.png", ASSETS / "avatar.png", ASSETS / "user.png"
HAS_LOGO = LOGO.is_file()
# Missing image files would raise, so fall back to Material icons (no emojis).
AVATARS = {
    # avatar.png is the logo cropped to fill the round chat avatar; logo.png is the fallback.
    "assistant": next((str(f) for f in (AVATAR_IMG, LOGO) if f.is_file()), ":material/medical_services:"),
    "user": str(USER_IMG) if USER_IMG.is_file() else ":material/person:",
}

st.set_page_config(page_title="School First Aid Assistant",
                   page_icon=str(LOGO) if HAS_LOGO else ":material/medical_services:")

# Navy sidebar with white text, rounded chat bubbles, navy headings.
# Alerts keep Streamlit's own colours: red stays reserved for the 911 banner.
st.markdown("""<style>
[data-testid="stSidebar"] { background-color: #0F2540; }
[data-testid="stSidebar"] :is(h1, h2, h3, p, li, strong, span, label) { color: #FFFFFF; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #D6DEEA; }
[data-testid="stSidebar"] hr { border-color: rgba(255, 255, 255, 0.25); }
[data-testid="stSidebar"] .stButton button {
  background: transparent; border: 1px solid #FFFFFF; }
[data-testid="stSidebar"] .stButton button:hover {
  background: #FFFFFF; border-color: #FFFFFF; }
[data-testid="stSidebar"] .stButton button:hover p { color: #0F2540; }
[data-testid="stMain"] :is(h1, h2, h3) { color: #0F2540; }
[data-testid="stChatMessage"] { border-radius: 16px; padding: 0.75rem 1rem;
  background-color: #F3F5F8; }
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def warm_up() -> bool:
    """Load the embedding model and FAISS index once per server process."""
    retrieve("first aid", k=1)  # raises on failure, so a failure is not cached
    return True


def ask(question: str) -> dict:
    """Call the pipeline; never let a traceback reach the page."""
    try:
        return answer(question)
    except Exception:
        logger.exception("pipeline failed")
        return {"type": "fallback", "message": UNEXPECTED_MESSAGE, "sources": [],
                "banner": False, "disclaimer": load_config()["disclaimer"]}


def render_sources(sources: list[dict]) -> None:
    """[n] in the answer is sources[n-1]."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for n, s in enumerate(sources, start=1):
            section = s.get("section") or s.get("topic") or "Untitled section"
            source = s.get("source") or "Unknown source"
            url = s.get("url")
            link = f" · [link]({url})" if url else ""
            st.markdown(f"**[{n}]** {section} — *{source}*{link}")


def render_result(result: dict) -> None:
    """Show one pipeline result according to its type."""
    kind, message = result.get("type"), result.get("message", "")

    if result.get("banner"):
        st.error(f"**{BANNER_TITLE}**\n\n{message}")
    elif kind == "answer":
        st.markdown(message)
        render_sources(result.get("sources") or [])
    elif kind == "refused":
        if result.get("reason") == "uncovered":
            st.info(message)  # topic outside the knowledge base
        else:
            st.warning(message)  # dosage or diagnosis
    elif message == OFFLINE_MESSAGE:
        st.warning(f"{message}\n\n{OLLAMA_HINT}")
    elif message == KB_UNAVAILABLE_MESSAGE:
        st.warning(message)
    else:  # fallback: nothing relevant found, or unexpected error
        st.info(message)

    if result.get("disclaimer"):  # None for emergencies, by design of the pipeline
        st.caption(result["disclaimer"])


# --- Sidebar ---------------------------------------------------------------
disclaimer = load_config()["disclaimer"]
with st.sidebar:
    if HAS_LOGO:
        st.image(str(LOGO), width=120)
    st.header("About this assistant")
    st.markdown(
        "**It can:** give step-by-step first aid for common school injuries "
        "(cuts, burns, nosebleeds, sprains and more), citing its sources.\n\n"
        "**It can't:** give medicine names or doses, diagnose injuries, or answer "
        "topics outside its first aid sources.\n\n"
        "**Emergency?** Call **911** or **143** (PH Red Cross) and alert the school nurse."
    )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption(disclaimer)

# --- Main ------------------------------------------------------------------
st.title("School First Aid Assistant")

kb_ready = True
with st.spinner("Loading the first aid knowledge base…"):
    try:
        warm_up()
    except Exception:
        logger.exception("warm-up failed")
        kb_ready = False
if not kb_ready:
    st.warning(KB_UNAVAILABLE_MESSAGE)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_result(msg["result"])

if question := st.chat_input("Ask a first aid question, e.g. How do I treat a minor burn?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Checking first aid guidance…"):
            result = ask(question)
        render_result(result)
    st.session_state.messages.append({"role": "assistant", "result": result})
