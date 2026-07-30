"""
streamlit_app.py — Streamlit web UI for the Research Harness.

Run with:
    streamlit run streamlit_app.py

This is a SEPARATE interface from the CLI (agent/controller.py).
It imports and calls the same underlying pipeline via `agent.controller.run`,
using a RunLogger whose sink feeds cleaned-up messages into a Streamlit
status container instead of printing to stdout.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research Harness",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── ANSI escape-code stripper ─────────────────────────────────────────────────
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    """Remove ANSI colour / style codes so Streamlit never sees them."""
    return _ANSI_RE.sub("", text)


# ── UI message formatter ─────────────────────────────────────────────────────

def format_ui_message(raw_msg: str) -> str | None:
    """Transform a raw CLI log line into a clean UI message.

    Returns a cleaned string, or ``None`` to suppress the line entirely.
    """
    msg = _strip_ansi(raw_msg).strip()
    if not msg:
        return None

    # --- Provider / model banner ---
    # "  Provider : HUGGINGFACE  |  Model: Qwen/Qwen2.5-3B-Instruct:featherless-ai"
    m = re.match(r"Provider\s*:\s*(\S+)\s*\|\s*Model:\s*(.+)", msg)
    if m:
        provider, model = m.group(1), m.group(2).strip()
        # Use just the model basename for readability
        short_model = model.split("/")[-1] if "/" in model else model
        return f"Using **{short_model}** via {provider.lower()}"

    # --- Step labels  [N/6] ... ---
    # We return these with a special prefix so the caller can also update the
    # status container's label.
    m = re.match(r"\[(\d+[b]?(?:\+\d+)?/6)\]\s*(.+)", msg)
    if m:
        step = m.group(1)
        text = m.group(2)
        color_map = {
            "1": "blue",
            "2": "orange",
            "3": "violet",
            "4": "green",
            "5": "blue",
        }
        # e.g., "5b+6/6" starts with "5", so we use red. Or fallback to gray.
        # Actually, let's just match the first character of the step.
        color = color_map.get(step[0], "gray")
        if step.startswith("5b+6"):
            color = "violet"
        return f":{color}[**[{step}]** {text}]"

    # --- Goal / Topics / Queries (indented detail lines from Step 1) ---
    m = re.match(r"Goal\s*:\s*(.+)", msg)
    if m:
        return f"🎯 Goal: {m.group(1)}"

    m = re.match(r"Topics?\s*:\s*(.+)", msg)
    if m:
        items = [t.strip() for t in m.group(1).split(",") if t.strip()]
        bullets = "\n".join(f"  - {t}" for t in items)
        return f"📋 Subtopics:\n{bullets}"

    m = re.match(r"Queries?\s*:\s*(.+)", msg)
    if m:
        items = [q.strip() for q in m.group(1).split(",") if q.strip()]
        bullets = "\n".join(f"  - {q}" for q in items)
        return f"🔎 Queries:\n{bullets}"

    # --- Search results count ---
    m = re.match(r"Found (\d+) unique search results", msg)
    if m:
        return f"Found **{m.group(1)}** unique search results"

    # --- Individual search result lines  "  1. [domain] title" ---
    m = re.match(r"(\d+)\.\s*\[(.+?)\]\s*(.*)", msg)
    if m:
        return f"  {m.group(1)}. {m.group(3)} ({m.group(2)})"

    # --- Document parse count ---
    m = re.match(r"Successfully parsed (\d+) documents", msg)
    if m:
        return f"Parsed **{m.group(1)}** documents"

    # --- Individual document lines "  1. Title (12345 chars)" ---
    m = re.match(r"(\d+)\.\s*(.+?)\s*\(\d+ chars\)", msg)
    if m:
        return f"  {m.group(1)}. {m.group(2)}"

    # --- BM25 / chunking transparency lines ---
    # "- [domain] Chunked into 15 paragraphs. BM25 selected top 3 for query: ..."
    m = re.match(
        r"-\s*\[(.+?)\]\s*Chunked into (\d+) paragraphs\.\s*BM25 selected top (\d+)",
        msg,
    )
    if m:
        return f"  📄 {m.group(1)}: **{m.group(3)}** paragraphs selected (of {m.group(2)})"

    # --- Extracted findings count ---
    m = re.match(r"Extracted (\d+) unique findings", msg)
    if m:
        return f"Extracted **{m.group(1)}** unique findings"

    # --- Finding distribution "  - domain: N findings" ---
    m = re.match(r"-\s*(.+?):\s*(\d+)\s*findings", msg)
    if m:
        return f"  • {m.group(1)}: {m.group(2)} findings"

    # --- Embedding model loading ---
    if re.match(r"\[verifier\]\s*Loading embedding model", msg):
        return "⏳ Loading verifier model…"

    if re.match(r"\[verifier\]\s*Online load failed", msg):
        return "⚠️ Online model load failed, retrying with cache…"

    if re.match(r"\[verifier\]\s*Embedding model loaded OK", msg):
        return "✅ Verifier model ready"

    # --- Verification summary ---
    m = re.match(r"Verified \(corroborated\)\s*:\s*(\d+)", msg)
    if m:
        return f"✅ Verified: **{m.group(1)}**"

    m = re.match(r"Low-confidence \(single\)\s*:\s*(\d+)", msg)
    if m:
        return f"⚠️ Low-confidence: **{m.group(1)}**"

    # --- Fallback warning ---
    if "No cross-source corroboration found" in msg:
        return "⚠️ No cross-source corroboration found — using all findings"
    if "Falling back to all single-source" in msg:
        return None  # already covered by the line above

    # --- Report assembled ---
    if "Report assembled OK" in msg:
        return "✅ Report assembled"

    # --- Token usage log (suppress) ---
    if re.match(r"\[INFO\]\s*Token usage saved to", msg):
        return None

    # --- Markdown report saved (suppress in UI) ---
    if re.match(r"\[INFO\]\s*Markdown report saved to", msg):
        return None

    # --- Catch-all: return the stripped message as-is ---
    return msg


# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main .block-container {
        padding-top: 2rem;
        max-width: 960px;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e1e2e 0%, #2a2a40 100%);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.3);
    }

    div[data-testid="stMetric"] label {
        color: #a0a0b8 !important;
        font-weight: 500;
        letter-spacing: 0.03em;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        font-weight: 700;
    }

    /* Expander styling */
    details[data-testid="stExpander"] {
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }

    /* Status container */
    div[data-testid="stStatusWidget"] {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://em-content.zobj.net/source/twitter/376/microscope_1f52c.png",
        width=64,
    )
    st.title("Research Harness")
    st.caption("AI-powered deep research pipeline")

    st.divider()

    topic = st.text_input(
        "Research Topic",
        value="",
        placeholder="e.g. quantum computing",
        help="The topic to research. Be as specific or broad as you like.",
    )

    provider = st.selectbox(
        "LLM Provider",
        options=["anthropic", "groq", "gemini", "ollama", "huggingface"],
        index=4,  # default to huggingface
        help="Which language-model provider to use for generation.",
    )

    col1, col2 = st.columns(2)
    with col1:
        depth = st.number_input(
            "Depth",
            min_value=1,
            max_value=5,
            value=2,
            help="Research depth (1 = shallow, 5 = deep).",
        )
    with col2:
        max_sources = st.number_input(
            "Max Sources",
            min_value=1,
            max_value=50,
            value=8,
            help="Maximum number of web sources to fetch.",
        )

    st.divider()

    run_button = st.button(
        "🚀  Research",
        use_container_width=True,
        type="primary",
        disabled=not topic.strip(),
    )

# ── Main area ─────────────────────────────────────────────────────────────────
if not run_button:
    st.markdown(
        """
        ## 🔬 Welcome to the Research Harness

        Configure your research parameters in the sidebar and click
        **Research** to start the pipeline.

        The system will:
        1. **Plan** subtopics and search queries
        2. **Search** the web for relevant sources
        3. **Fetch & parse** source documents
        4. **Extract** factual findings (BM25 + LLM)
        5. **Verify** findings via cross-source corroboration
        6. **Synthesize** a comprehensive research report
        """,
    )
    st.stop()

# ── Run the pipeline ──────────────────────────────────────────────────────────
try:
    # Late imports so Streamlit page loads fast even before deps are resolved
    import config  # noqa: F811
    from llm.client import set_provider
    from logs.run_logger import RunLogger
    from models.plan import ResearchRequest
    from agent.controller import run as run_pipeline
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

    # Configure provider
    set_provider(provider)

    request = ResearchRequest(
        topic=topic.strip(),
        depth=depth,
        max_sources=max_sources,
    )

    ctx = get_script_run_ctx()

    with st.status("Running research…", expanded=True) as status:

        import threading
        _write_lock = threading.Lock()

        def _ui_sink(raw_msg: str) -> None:
            """Sink for RunLogger — formats and writes to the status container."""
            try:
                if ctx:
                    add_script_run_ctx(ctx=ctx)
                cleaned = format_ui_message(raw_msg)
                if cleaned is not None:
                    with _write_lock:
                        status.write(cleaned)
            except Exception:
                # Thread context may be invalid; fall back to stderr silently
                import sys
                print(raw_msg, file=sys.stderr)

        logger = RunLogger(sink=_ui_sink)
        final_report = run_pipeline(request, logger=logger)

        status.update(
            label="Research complete ✅", state="complete", expanded=False
        )


    # ── Render the report ─────────────────────────────────────────────────
    st.markdown(f"# 📝 Research Report: {topic}")

    # Metrics row
    n_verified = 0
    n_low = 0
    # Parse counts from logger lines
    for line in logger.lines:
        clean = _strip_ansi(line).strip()
        m = re.match(r"Verified \(corroborated\)\s*:\s*(\d+)", clean)
        if m:
            n_verified = int(m.group(1))
        m = re.match(r"Low-confidence \(single\)\s*:\s*(\d+)", clean)
        if m:
            n_low = int(m.group(1))

    col_v, col_l = st.columns(2)
    with col_v:
        st.metric("Verified Findings", n_verified)
    with col_l:
        st.metric("Low-Confidence Findings", n_low)

    # Executive Summary
    st.subheader("Executive Summary")
    st.write(final_report.summary)

    # Report sections as expanders
    for section_name, section_body in final_report.sections.items():
        if section_name == "References":
            continue  # Rendered separately below
        with st.expander(
            section_name,
            expanded=(section_name == "Key Findings"),
        ):
            st.markdown(section_body)

    # References
    if final_report.citations:
        st.subheader("References")
        md_bullets = "\n".join(
            f"- [{url}]({url})" for url in final_report.citations
        )
        st.markdown(md_bullets)

except Exception as exc:
    import traceback
    st.error(f"Pipeline failed: {repr(exc)}")
    with st.expander("Show Traceback"):
        st.code(traceback.format_exc(), language="text")
