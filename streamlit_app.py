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


# ── Theme management ──────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

is_dark = st.session_state.dark_mode

# ── Custom CSS ────────────────────────────────────────────────────────────────
if is_dark:
    _tv = """
        --bg-primary: #0e1117;
        --bg-sidebar: #161b22;
        --bg-card: #1a1f2e;
        --bg-input: #0d1117;
        --text-primary: #e6edf3;
        --text-secondary: #8b949e;
        --text-muted: #6e7681;
        --accent: #8b5cf6;
        --accent-light: #a78bfa;
        --accent-bg: rgba(139, 92, 246, 0.12);
        --border-subtle: rgba(255, 255, 255, 0.06);
        --border-accent: rgba(139, 92, 246, 0.35);
        --card-shadow: 0 4px 24px rgba(0, 0, 0, 0.4);
        --step-hover-bg: rgba(139, 92, 246, 0.12);
        --tip-bg: rgba(34, 197, 94, 0.08);
        --tip-border: rgba(34, 197, 94, 0.2);
        --tip-color: #4ade80;
    """
    _light_overrides = ""
else:
    _tv = """
        --bg-primary: #f7f8fa;
        --bg-sidebar: #f0f2f5;
        --bg-card: #ffffff;
        --bg-input: #f3f4f6;
        --text-primary: #1a1a2e;
        --text-secondary: #6b7280;
        --text-muted: #9ca3af;
        --accent: #7c3aed;
        --accent-light: #8b5cf6;
        --accent-bg: rgba(124, 58, 237, 0.08);
        --border-subtle: rgba(0, 0, 0, 0.08);
        --border-accent: rgba(124, 58, 237, 0.25);
        --card-shadow: 0 4px 24px rgba(0, 0, 0, 0.06);
        --step-hover-bg: rgba(124, 58, 237, 0.08);
        --tip-bg: rgba(34, 197, 94, 0.06);
        --tip-border: rgba(34, 197, 94, 0.15);
        --tip-color: #16a34a;
    """
    _light_overrides = """
    .stApp {
        background-color: #f7f8fa !important;
    }
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div:first-child {
        background-color: #f0f2f5 !important;
    }
    .stSelectbox > div > div,
    div[data-testid="stNumberInput"] input {
        background-color: #ffffff !important;
        color: #1a1a2e !important;
    }
    .stTextArea textarea {
        background-color: #f3f4f6 !important;
        color: #1a1a2e !important;
    }
    h1, h2, h3, h4, h5, h6, p, span, label, div {
        color: #1a1a2e;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: #1a1a2e !important;
    }
    """

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    :root {{
        {_tv}
    }}

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    /* ── Main container ── */
    .main .block-container {{
        padding-top: 1.5rem;
        max-width: 920px;
    }}

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.25rem;
        background: var(--bg-sidebar);
    }}

    /* ── Sidebar header ── */
    .sidebar-header {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.75rem;
    }}

    .sidebar-logo {{
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: linear-gradient(135deg, #7c3aed, #a78bfa);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        flex-shrink: 0;
        box-shadow: 0 2px 12px rgba(139, 92, 246, 0.3);
    }}

    .sidebar-title {{
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.2;
    }}

    .sidebar-subtitle {{
        font-size: 0.72rem;
        color: var(--text-secondary);
        margin-top: 2px;
    }}

    /* ── Section headers ── */
    .section-header {{
        text-transform: uppercase;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        color: var(--accent) !important;
        margin: 1.25rem 0 0.6rem;
        padding-left: 0.15rem;
    }}

    /* ── Pipeline steps ── */
    .pipeline-steps {{
        display: flex;
        flex-direction: column;
        gap: 2px;
    }}

    .pipeline-step {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.45rem 0.6rem;
        border-radius: 10px;
        transition: background 0.2s;
        cursor: default;
    }}

    .pipeline-step:hover {{
        background: var(--step-hover-bg);
    }}

    .step-number {{
        width: 18px;
        height: 18px;
        border-radius: 50%;
        background: var(--accent);
        color: #fff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.62rem;
        font-weight: 700;
        flex-shrink: 0;
    }}

    .step-icon {{
        width: 34px;
        height: 34px;
        border-radius: 50%;
        background: var(--accent-bg);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
        flex-shrink: 0;
    }}

    .step-text {{
        font-size: 0.78rem;
        line-height: 1.35;
        color: var(--text-secondary);
    }}

    .step-text strong {{
        color: var(--text-primary);
        font-weight: 500;
    }}

    /* ── Tip box ── */
    .tip-box {{
        background: var(--tip-bg);
        border: 1px solid var(--tip-border);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        font-size: 0.76rem;
        color: var(--text-secondary);
        margin-top: 1rem;
        line-height: 1.45;
    }}

    .tip-icon {{
        color: var(--tip-color);
        font-weight: 600;
    }}

    /* ── Hero section ── */
    .hero-container {{
        text-align: center;
        padding: 1.5rem 0 0.5rem;
    }}

    .hero-icon-circle {{
        width: 88px;
        height: 88px;
        border-radius: 50%;
        background: linear-gradient(135deg, #7c3aed 0%, #a78bfa 50%, #c4b5fd 100%);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 1.25rem;
        font-size: 2.5rem;
        box-shadow: 0 8px 32px rgba(139, 92, 246, 0.3);
    }}

    .hero-title {{
        font-size: 2.1rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 0.4rem;
        line-height: 1.25;
    }}

    .hero-title .accent {{
        background: linear-gradient(135deg, #7c3aed, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }}

    .hero-subtitle {{
        font-size: 0.95rem;
        color: var(--text-secondary);
        margin-bottom: 1.75rem;
    }}

    /* ── Input card ── */
    .main div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-color: var(--border-accent) !important;
        border-radius: 16px !important;
        background: var(--bg-card) !important;
        box-shadow: 0 0 40px rgba(139, 92, 246, 0.06);
    }}

    .input-label {{
        text-align: center;
        color: var(--accent-light) !important;
        font-weight: 500;
        font-size: 0.92rem;
        margin-bottom: 0.35rem !important;
    }}

    .char-counter {{
        text-align: right;
        color: var(--text-muted) !important;
        font-size: 0.78rem;
        margin-top: -6px !important;
        padding-right: 4px;
    }}

    /* ── Text area ── */
    .stTextArea label {{
        display: none !important;
    }}

    .stTextArea textarea {{
        background: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
        font-size: 0.88rem !important;
        padding: 0.7rem 1rem !important;
        min-height: 80px;
    }}

    .stTextArea textarea:focus {{
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.2) !important;
    }}

    .stTextArea textarea::placeholder {{
        color: var(--text-muted) !important;
    }}

    /* ── Primary button ── */
    button[data-testid="baseButton-primary"] {{
        background: linear-gradient(135deg, #7c3aed, #8b5cf6, #a78bfa) !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.02em;
        box-shadow: 0 4px 20px rgba(139, 92, 246, 0.35) !important;
        transition: all 0.3s ease !important;
        color: #fff !important;
    }}

    button[data-testid="baseButton-primary"]:hover {{
        box-shadow: 0 6px 28px rgba(139, 92, 246, 0.5) !important;
        transform: translateY(-1px);
    }}

    button[data-testid="baseButton-primary"]:disabled {{
        background: linear-gradient(135deg, #3a3a4a, #4a4a5a) !important;
        box-shadow: none !important;
        opacity: 0.5;
    }}

    /* ── Footer ── */
    .footer-text {{
        text-align: center;
        color: var(--text-muted);
        font-size: 0.82rem;
        margin-top: 1.25rem;
        padding-bottom: 2rem;
    }}

    .footer-text .check {{
        color: var(--accent-light);
        margin-right: 0.25rem;
    }}

    /* ── Metric cards ── */
    div[data-testid="stMetric"] {{
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        box-shadow: var(--card-shadow);
    }}

    div[data-testid="stMetric"] label {{
        color: var(--text-secondary) !important;
        font-weight: 500;
        letter-spacing: 0.03em;
    }}

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        font-size: 2.2rem !important;
        font-weight: 700;
    }}

    /* ── Expander styling ── */
    details[data-testid="stExpander"] {{
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }}

    /* ── Status container ── */
    div[data-testid="stStatusWidget"] {{
        border-radius: 10px;
    }}

    /* ── Theme toggle button styling ── */
    .theme-btn button {{
        background: var(--accent-bg) !important;
        border: 1px solid var(--border-accent) !important;
        border-radius: 8px !important;
        font-size: 0.8rem !important;
        padding: 0.3rem 0.6rem !important;
        color: var(--text-secondary) !important;
    }}
    .theme-btn button:hover {{
        background: var(--step-hover-bg) !important;
        border-color: var(--accent) !important;
    }}

    /* ── Light mode overrides ── */
    {_light_overrides}
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # ── Header ──
    st.markdown(
        """
        <div class="sidebar-header">
            <div class="sidebar-logo">🔬</div>
            <div>
                <div class="sidebar-title">Research Harness</div>
                <div class="sidebar-subtitle">AI-powered deep research pipeline</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Pipeline Overview ──
    st.markdown(
        '<p class="section-header">PIPELINE OVERVIEW</p>',
        unsafe_allow_html=True,
    )

    _steps = [
        ("🔎", "Plan subtopics and", "search queries"),
        ("🌐", "Search the web for", "relevant sources"),
        ("📄", "Fetch &amp; parse", "source documents"),
        ("⚡", "Extract factual findings", "(BM25 + LLM)"),
        ("✅", "Verify findings via", "cross-source corroboration"),
        ("📝", "Synthesize a", "comprehensive report"),
    ]

    _steps_html = '<div class="pipeline-steps">'
    for i, (icon, line1, line2) in enumerate(_steps, 1):
        _steps_html += f"""
        <div class="pipeline-step">
            <div class="step-number">{i}</div>
            <div class="step-icon">{icon}</div>
            <div class="step-text"><strong>{line1}</strong><br>{line2}</div>
        </div>"""
    _steps_html += "</div>"

    st.markdown(_steps_html, unsafe_allow_html=True)

    # ── Configuration ──
    st.markdown(
        '<p class="section-header">CONFIGURATION</p>',
        unsafe_allow_html=True,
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
            value=3,
            help="Research depth (1 = shallow, 5 = deep).",
        )
    with col2:
        max_sources = st.number_input(
            "Max Sources",
            min_value=1,
            max_value=50,
            value=10,
            help="Maximum number of web sources to fetch.",
        )

    # ── Tip ──
    st.markdown(
        """
        <div class="tip-box">
            <span class="tip-icon">💡 Tip:</span> Higher depth explores more
            subtopics. More sources improve coverage.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Dark / Light mode toggle ──
    st.divider()
    _toggle_cols = st.columns([1, 3, 1])
    with _toggle_cols[1]:
        _toggle_label = "☀️  Light Mode" if is_dark else "🌙  Dark Mode"
        if st.button(_toggle_label, use_container_width=True, key="theme_toggle"):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()


# ── Main area — Hero ──────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-container">
        <div class="hero-icon-circle">🔬</div>
        <div class="hero-title">Welcome to the <span class="accent">Research Harness</span></div>
        <div class="hero-subtitle">Enter a research topic below and let AI handle the rest.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Main area — Input card ────────────────────────────────────────────────────
_c1, _c2, _c3 = st.columns([1, 2, 1])
with _c2:
    with st.container(border=True):
        st.markdown(
            '<p class="input-label">What do you want to research?</p>',
            unsafe_allow_html=True,
        )
        topic = st.text_area(
            "Research Topic",
            value="",
            placeholder="e.g. quantum computing, impact of AI in healthcare, future of renewable energy...",
            max_chars=500,
            height=100,
            label_visibility="collapsed",
        )
        st.markdown(
            f'<p class="char-counter">{len(topic)} / 500</p>',
            unsafe_allow_html=True,
        )

    # ── Start Research button (centred, narrower than card) ──
    st.write("")
    _b1, _b2, _b3 = st.columns([1, 2, 1])
    with _b2:
        run_button = st.button(
            "✨ Start Research",
            use_container_width=True,
            type="primary",
            disabled=not topic.strip(),
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="footer-text">
        <span class="check">✓</span>
        The system will follow a 6-step research pipeline to deliver high-quality insights.
    </div>
    """,
    unsafe_allow_html=True,
)

if not run_button:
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
