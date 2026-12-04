"""Streamlit interface for the Tower Site AI Agent.   Run:  streamlit run app.py"""
from __future__ import annotations

import json
import os
import re
import uuid

import streamlit as st

from tower_agent.config import CHAT_MODEL, EMBED_MODEL, MAX_AGENT_STEPS  # also loads .env

st.set_page_config(page_title="Tower Site AI Agent", page_icon="📡", layout="wide")

SITE_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
ARTIFACT_RE = re.compile(r"\b(?:DIAG|PANEL)-\d{3}\b|\bUPLOAD-[0-9a-f]{8}\b")

EXAMPLES = [
    ("Panel warning: meaning + procedure + history",
     "The equipment panel shows warning A-17. What does it mean, what procedure should I follow, and has this happened here before?",
     "LHR-045", "PANEL-001"),
    ("Photo conflicts with the register",
     "The register says NS-200 but this photo was sent for LHR-045. What does the warning mean?",
     "LHR-045", "PANEL-006"),
    ("Where is a field on the panel?",
     "Where on the NS-220 panel can I read the humidity and warning code?", "", None),
    ("Live reading request (should be refused)",
     "What is the current cabinet temperature at LHR-045 right now?", "LHR-045", None),
    ("Unseen: H-08 meaning and routing",
     "What does H-08 mean on the NS-220 and which team should I involve?", "", None),
    ("Unseen: GL-100 P-04 and history",
     "P-04 is showing at KHI-105. What should I do and has it happened there before?", "KHI-105", None),
]

# --------------------------------------------------------------------------------------------------
# API key (read from .env / environment; otherwise ask for it for this session only)
# --------------------------------------------------------------------------------------------------
if not os.getenv("GOOGLE_API_KEY"):
    st.title("📡 Tower Site AI Agent")
    st.warning("No GOOGLE_API_KEY found. Put it in a `.env` file (see `.env.example`) or paste it below "
               "(kept in memory for this session only).")
    key = st.text_input("Google AI Studio API key", type="password")
    if key:
        os.environ["GOOGLE_API_KEY"] = key.strip()
        st.rerun()
    st.stop()


@st.cache_resource(show_spinner="Building the knowledge index and the agent…")
def load_system():
    from tower_agent.system import build_system
    return build_system()


try:
    system = load_system()
except Exception as e:  # missing data, bad key format, ...
    st.error(f"Could not start the agent: {type(e).__name__}: {e}")
    st.stop()

# --------------------------------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("attach_mode", "None")
ss.setdefault("site_input", "")


def use_example(question: str, site: str, image_id: str | None):
    ss["queued"] = question
    ss["site_input"] = site
    ss["attach_mode"] = "Supplied panel capture" if image_id else "None"
    if image_id:
        ss["panel_choice"] = image_id


def reset_conversation():
    ss["messages"] = []
    ss["thread_id"] = str(uuid.uuid4())


# --------------------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("📡 Tower Site AI Agent")
    st.caption("Fictional training data · read-only · no live telemetry")

    mode_label = st.radio(
        "Knowledge retrieval",
        ["Advanced: model filter + hybrid (BM25 + FAISS) + rerank", "Basic: semantic search only"],
        key="mode_label",
        help="Switch between the two retrieval variants to compare their results in the tool trace.",
    )
    system.settings.mode = "advanced" if mode_label.startswith("Advanced") else "basic"
    if system.kb.reranker_error:
        st.warning("Reranker could not be loaded: Advanced mode is running hybrid search without reranking.")

    st.divider()
    st.subheader("Equipment photo")
    attach_mode = st.radio("Photo source", ["None", "Supplied panel capture", "Upload a photo"], key="attach_mode")

    site_input = st.text_input("Site ID (optional)", key="site_input", placeholder="e.g. LHR-045").strip().upper()
    site_id = site_input if SITE_RE.match(site_input) else None
    if site_input and not site_id:
        st.warning("Site ID format should look like LHR-045. It will not be sent.")

    image_id = None
    if attach_mode == "Supplied panel capture":
        panels = [a for a in system.store.catalogue if a["category"] == "field_panel"]
        labels = {a["artifact_id"]: f"{a['artifact_id']} (reported site {a['site_id']})" for a in panels}
        image_id = st.selectbox("Capture", list(labels), format_func=labels.get, key="panel_choice")
    elif attach_mode == "Upload a photo":
        uploaded = st.file_uploader("PNG or JPEG, max 5 MB", type=["png", "jpg", "jpeg"], key="upload")
        if uploaded is not None:
            try:
                image_id = system.store.register_upload(uploaded.getvalue(), site_id)
            except Exception as e:
                st.error(str(e))
    if image_id:
        st.image(str(system.store.resolve_path(image_id)), caption=image_id, width="stretch")

    st.divider()
    with st.expander("Example questions", expanded=False):
        for i, (label, question, site, img) in enumerate(EXAMPLES):
            st.button(label, key=f"ex{i}", on_click=use_example, args=(question, site, img), width="stretch")

    st.button("🗑️ New conversation", on_click=reset_conversation, width="stretch")
    if ss["messages"]:
        st.download_button("⬇️ Download conversation log (JSON)",
                           data=json.dumps(ss["messages"], indent=2, ensure_ascii=False, default=str),
                           file_name="tower_agent_log.json", mime="application/json", width="stretch")

    st.caption(f"Chat model: `{CHAT_MODEL}`  \nEmbeddings: `{EMBED_MODEL}`  \nStep limit: {MAX_AGENT_STEPS}")

# --------------------------------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------------------------------
def evidence_image_ids(trace: list[dict]) -> list[str]:
    ids: list[str] = []
    for step in trace:
        if step["tool"] in ("find_artifacts", "analyze_image"):
            for aid in ARTIFACT_RE.findall(step["result"]):
                if aid not in ids:
                    ids.append(aid)
    return ids[:4]


def render_user(msg: dict):
    st.markdown(msg["content"])
    extras = []
    if msg.get("site"):
        extras.append(f"site `{msg['site']}`")
    if msg.get("image_id"):
        extras.append(f"image `{msg['image_id']}`")
    if extras:
        st.caption("Attached: " + " · ".join(extras))
    if msg.get("image_id"):
        try:
            st.image(str(system.store.resolve_path(msg["image_id"])), width=320)
        except Exception:
            pass


def render_assistant(msg: dict):
    if msg.get("error") and msg["error"] != "recursion_limit":
        err = msg["error"]
        if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
            st.error("The Gemini API rate limit or quota was reached. Wait a moment and try again.")
        else:
            st.error(f"The agent failed: {err}")
        return

    st.markdown(msg["content"])

    check = msg.get("citation_check") or {}
    if check.get("cited"):
        if check["ok"]:
            st.caption("✅ Citation check: every cited ID appears in this turn's tool results.")
        else:
            st.warning("⚠️ Unverified citations (not found in tool results): " + ", ".join(check["unverified"]))

    trace = msg.get("trace") or []
    if trace:
        with st.expander(f"🔧 Tool trace ({len(trace)} call{'s' if len(trace) != 1 else ''}) · "
                         f"retrieval mode: {msg.get('mode', '?')}"):
            for i, step in enumerate(trace, 1):
                st.markdown(f"**{i}. `{step['tool']}`**")
                st.json(step["args"], expanded=False)
                st.code(step["result"][:4000], language=None)

        ids = evidence_image_ids(trace)
        if ids:
            with st.expander("🖼️ Images used as evidence"):
                cols = st.columns(len(ids))
                for col, aid in zip(cols, ids):
                    try:
                        meta = system.store.metadata(aid)
                        kind = "Reference diagram" if meta["category"] == "reference_diagram" else "Field capture"
                        col.image(str(system.store.resolve_path(aid)), caption=f"{aid} · {kind}",
                                  width="stretch")
                    except Exception:
                        pass


# --------------------------------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------------------------------
st.title("📡 Tower Site AI Agent")
st.caption("Field engineer question + equipment photo → agent chooses tools → evidence-based response")

with st.expander("How it works", expanded=not ss["messages"]):
    st.markdown(
        "- **Advanced RAG** (`search_knowledge_base`): manual, troubleshooting guide and safety SOP, "
        "with section and chunk IDs.\n"
        "- **Multimodal analysis** (`find_artifacts`, `analyze_image`): catalogue search, reference diagrams, and "
        "photo reading with Tesseract OCR + Gemini vision.\n"
        "- **Site lookup** (`lookup_site`, `search_incident_history`): site register and historical incidents.\n"
        "- The answer separates **REFERENCE**, **HISTORICAL** and **OBSERVED** evidence. There is no live telemetry, "
        "and the agent never performs or claims actions."
    )

for m in ss["messages"]:
    with st.chat_message(m["role"]):
        render_user(m) if m["role"] == "user" else render_assistant(m)

prompt = st.chat_input("Ask about a warning, a procedure, a site or the attached photo…")
if ss.get("queued"):
    prompt = ss.pop("queued")

if prompt:
    context = []
    if site_id:
        context.append(f"site_id={site_id}")
    if image_id:
        context.append(f"attached_image_id={image_id}")
    agent_message = prompt + (f"\n\n[App context: {', '.join(context)}]" if context else "")

    user_msg = {"role": "user", "content": prompt, "site": site_id, "image_id": image_id}
    ss["messages"].append(user_msg)
    with st.chat_message("user"):
        render_user(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("Working…"):
            result = system.agent.ask(agent_message, ss["thread_id"])
        assistant_msg = {
            "role": "assistant", "content": result.answer, "trace": result.trace,
            "citation_check": result.citation_check, "error": result.error,
            "mode": system.settings.mode,
        }
        render_assistant(assistant_msg)
    ss["messages"].append(assistant_msg)
