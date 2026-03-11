"""
Streamlit Demo UI — SEC EDGAR Financial Intelligence RAG Pipeline
"""

import sys
import os
import json
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import RAGPipeline
from observability.tracer import read_traces, clear_traces
from pipeline.ingestion import TARGET_COMPANIES

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SEC Filing Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
    background-color: #ffffff !important;
    color: #111827;
}

section[data-testid="stSidebar"] {
    background-color: #f9fafb !important;
}

.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.hero-sub {
    font-size: 1rem;
    color: #6b7280;
    margin-bottom: 2rem;
}

.confidence-high   { color: #16a34a; font-weight: 600; }
.confidence-medium { color: #d97706; font-weight: 600; }
.confidence-low    { color: #dc2626; font-weight: 600; }

.citation-tag {
    display: inline-block;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 6px;
    padding: 0.25rem 0.75rem;
    margin: 0.25rem;
    font-size: 0.82rem;
    color: #1d4ed8;
}

.metric-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}

.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #2563eb;
}

.metric-label {
    font-size: 0.78rem;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.chunk-card {
    background: #f8f9fb;
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    padding: 1rem;
    margin-bottom: 0.75rem;
    font-size: 0.85rem;
    color: #374151;
}

.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #111827;
    border-bottom: 2px solid #e5e7eb;
    padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem 0;
}

.stButton > button {
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-weight: 600;
    font-size: 0.95rem;
    transition: opacity 0.2s;
}

.stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)

# ── Pipeline Init (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline():
    pipeline = RAGPipeline()
    pipeline.ensure_data_loaded()
    return pipeline

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    company_options = ["All Companies"] + [f"{c['name']} ({c['ticker']})" for c in TARGET_COMPANIES]
    selected_company = st.selectbox("🏢 Filter by Company", company_options)
    ticker_filter = None
    if selected_company != "All Companies":
        ticker_filter = selected_company.split("(")[1].replace(")", "").strip()

    st.markdown("---")
    st.markdown("### 📂 Data Coverage")
    for c in TARGET_COMPANIES:
        st.markdown(f"- {c['ticker']} — 10-K + 10-Q")

    st.markdown("---")
    st.markdown("### 📦 Vector Store")
    try:
        pipeline = load_pipeline()
        stats = pipeline.vector_store.get_collection_stats()
        st.success(f"{stats['total_chunks']:,} chunks indexed")
    except Exception as e:
        st.warning("Initializing...")

    if st.button("🔄 Re-ingest Data", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()

# ── Ticker auto-detection ─────────────────────────────────────────────────────
TICKER_KEYWORDS = {
    "AAPL": ["apple", "aapl", "iphone", "mac", "tim cook"],
    "MSFT": ["microsoft", "msft", "azure", "windows", "satya"],
    "GOOGL": ["google", "googl", "alphabet", "youtube", "gemini", "sundar"],
    "AMZN": ["amazon", "amzn", "aws", "bezos", "andy jassy"],
    "NVDA": ["nvidia", "nvda", "gpu", "blackwell", "jensen"],
}

def auto_detect_ticker(query: str, manual_filter: str) -> str:
    """Auto-detect company ticker from query text if no manual filter set."""
    if manual_filter:
        return manual_filter
    q = query.lower()
    for ticker, keywords in TICKER_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return ticker
    return None

# ── Session state init ────────────────────────────────────────────────────────
if "result_cache" not in st.session_state:
    st.session_state.result_cache = {}
if "last_run_key" not in st.session_state:
    st.session_state.last_run_key = None

# ── Chart Renderer ───────────────────────────────────────────────────────────
def render_chart(chart_data: dict):
    """Render a Plotly bar or line chart from LLM-extracted chart_data dict."""
    if not chart_data or not chart_data.get("series"):
        return

    # Flatten all series into a single DataFrame
    rows = []
    for series in chart_data["series"]:
        for point in series["data"]:
            rows.append({
                "x": str(point["x"]),
                "y": float(point["y"]),
                "Series": series["name"],
            })
    if not rows:
        return

    df_chart = pd.DataFrame(rows)
    multi_series = df_chart["Series"].nunique() > 1

    color_arg = "Series" if multi_series else None
    chart_type = chart_data.get("chart_type", "bar")

    if chart_type == "line":
        fig = px.line(
            df_chart, x="x", y="y", color=color_arg,
            title=chart_data.get("title", ""),
            labels={"x": chart_data.get("x_label", ""), "y": chart_data.get("y_label", "")},
            markers=True,
        )
    else:
        barmode = "group" if multi_series else "relative"
        fig = px.bar(
            df_chart, x="x", y="y", color=color_arg,
            title=chart_data.get("title", ""),
            labels={"x": chart_data.get("x_label", ""), "y": chart_data.get("y_label", "")},
            barmode=barmode,
            text_auto=".2s",
        )

    fig.update_layout(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", size=13, color="#111827"),
        title_font=dict(size=15, color="#111827", family="Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60, b=40, l=40, r=20),
        xaxis=dict(gridcolor="#f3f4f6"),
        yaxis=dict(gridcolor="#f3f4f6"),
    )
    fig.update_traces(marker_line_width=0)

    st.plotly_chart(fig, use_container_width=True)

# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab_query, tab_observe, tab_eval = st.tabs(["🔍 Query", "📡 Observability", "📊 Evaluation"])

# ── Query Tab ─────────────────────────────────────────────────────────────────
# Persist query text using session_state — must init before the widget
if "query_text" not in st.session_state:
    st.session_state.query_text = ""

# Callbacks — run BEFORE widgets render (Streamlit requirement for widget-bound keys)
def _set_query(q: str):
    st.session_state.query_text = q

def _clear_query():
    st.session_state.query_text = ""
    st.session_state.last_run_key = None

with tab_query:
    st.markdown('<div class="hero-title">SEC Filing Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Ask natural language questions about Apple, Microsoft, Google, Amazon & Nvidia SEC filings</div>', unsafe_allow_html=True)

    # Sample questions — on_click callback pre-fills text_area safely
    st.markdown("**💡 Try these:**")
    sample_questions = [
        "What are Apple's primary risk factors in their latest 10-K?",
        "How does Microsoft generate revenue from Azure?",
        "What is NVIDIA's strategy for AI and data center growth?",
        "What cybersecurity risks does Amazon disclose?",
        "How does Alphabet describe competition risks from AI?",
    ]
    cols = st.columns(3)
    for i, q in enumerate(sample_questions):
        cols[i % 3].button(
            q[:45] + "...",
            key=f"sample_{i}",
            use_container_width=True,
            on_click=_set_query,
            args=(q,),
        )

    st.markdown("---")

    # key= persists value across re-renders; callbacks above modify it safely
    query_input = st.text_area(
        "Ask a question about SEC filings:",
        key="query_text",
        height=100,
        placeholder="e.g. What are the main growth drivers for Microsoft in FY2024?",
    )

    run_col, clear_col, _ = st.columns([1, 1, 2])
    run_btn = run_col.button("🚀 Run Pipeline", use_container_width=True)
    clear_col.button("🗑️ Clear", use_container_width=True, on_click=_clear_query)


    if run_btn and query_input.strip():
        effective_ticker = auto_detect_ticker(query_input.strip(), ticker_filter)
        cache_key = f"{query_input.strip()}|{effective_ticker}"

        if cache_key == st.session_state.last_run_key and cache_key in st.session_state.result_cache:
            # ── Cached — show instantly ───────────────────────────────────────
            result = st.session_state.result_cache[cache_key]
            st.info("⚡ Cached result — click 🗑️ Clear to run a fresh query.")
            conf_class = f"confidence-{result['confidence'].lower()}"
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; align-items:center;
                        background:#f0f7ff; border:1px solid #bfdbfe; border-left:4px solid #2563eb;
                        border-radius:10px 10px 0 0; padding:0.65rem 1.25rem; margin-top:1rem;">
                <span style="color:#1e40af; font-size:0.82rem; font-weight:600;">📋 ANSWER</span>
                <span class="{conf_class}">● {result['confidence']} CONFIDENCE</span>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(result['answer'])
        else:
            # ── Streaming — retrieval first, then stream tokens live ──────────
            result = None
            try:
                pipeline = load_pipeline()
                with st.spinner("🔍 Agent 1: Retrieving relevant chunks..."):
                    stream_meta = pipeline.stream_query(
                        query_input.strip(), ticker=effective_ticker
                    )
                if effective_ticker and effective_ticker != ticker_filter:
                    st.caption(f"🎯 Auto-detected company: **{effective_ticker}**")

                # Show confidence badge immediately (pre-computed from chunk scores)
                conf_class = f"confidence-{stream_meta['confidence'].lower()}"
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between; align-items:center;
                            background:#f0f7ff; border:1px solid #bfdbfe; border-left:4px solid #2563eb;
                            border-radius:10px 10px 0 0; padding:0.65rem 1.25rem; margin-top:1rem;">
                    <span style="color:#1e40af; font-size:0.82rem; font-weight:600;">📋 ANSWER</span>
                    <span class="{conf_class}">● {stream_meta['confidence']} CONFIDENCE</span>
                </div>
                """, unsafe_allow_html=True)

                # Stream tokens live — returns full text when complete
                st.caption("💡 Agent 2: Generating answer...")
                answer_text = st.write_stream(stream_meta["token_stream"])

                # Extract chart data from the fully streamed answer
                with st.spinner("📊 Extracting chart data..."):
                    chart_data = pipeline.synthesis_agent._extract_chart_data(answer_text)

                result = {**stream_meta, "answer": answer_text,
                          "total_latency_ms": stream_meta["retrieval_latency_ms"],
                          "tokens_used": -2,
                          "chart_data": chart_data}
                st.session_state.result_cache[cache_key] = result
                st.session_state.last_run_key = cache_key

            except Exception as e:
                st.error(f"Pipeline error: {e}")


        # ── Citations + Metrics (after stream completes) ─────────────────────
        if result:
            # Chart — only rendered when LLM extracted numerical data
            if result.get("chart_data"):
                st.markdown('<div class="section-header">📈 Chart</div>', unsafe_allow_html=True)
                render_chart(result["chart_data"])

            st.markdown('<div class="section-header">📄 Sources</div>', unsafe_allow_html=True)
            citation_html = " ".join([f'<span class="citation-tag">{c}</span>' for c in result["citations"]])
            st.markdown(citation_html, unsafe_allow_html=True)

            st.markdown('<div class="section-header">⚡ Pipeline Metrics</div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Retrieval Latency", f"{result['retrieval_latency_ms']}ms")
            m2.metric("Chunks Retrieved", len(result["chunks"]))
            m3.metric("Top Relevance Score", f"{result['chunks'][0]['score']:.2f}" if result["chunks"] else "—")
            m4.metric("Confidence", result["confidence"])

            with st.expander("🔬 View Retrieved Chunks"):
                for i, chunk in enumerate(result["chunks"], 1):
                    st.markdown(f"""
                    <div class="chunk-card">
                        <strong>[Source {i}]</strong> {chunk['company']} — {chunk['filing_type']} ({chunk['filing_date']})
                        &nbsp;|&nbsp; Score: <strong>{chunk['score']:.3f}</strong>
                        <hr style="border-color:#e5e7eb; margin:0.5rem 0">
                        {chunk['text'][:500]}...
                    </div>
                    """, unsafe_allow_html=True)

    elif run_btn:
        st.warning("Please enter a question.")

# ── Observability Tab ─────────────────────────────────────────────────────────
with tab_observe:
    st.markdown("### 📡 Agent Trace Logs")
    st.markdown("Every agent invocation is logged here in real-time.")

    col_refresh, col_clear = st.columns([1, 1])
    if col_refresh.button("🔄 Refresh", use_container_width=True):
        st.rerun()
    if col_clear.button("🗑️ Clear Logs", use_container_width=True):
        clear_traces()
        st.rerun()

    traces = read_traces(limit=50)
    if traces:
        df = pd.DataFrame(traces)
        display_cols = [c for c in ["timestamp", "agent", "query", "latency_ms", "chunks_retrieved", "tokens_used", "confidence", "top_chunk_score"] if c in df.columns]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

        st.markdown("#### Raw JSONL Trace (Latest 5)")
        for t in traces[:5]:
            st.code(json.dumps(t, indent=2), language="json")
    else:
        st.info("No traces yet. Run a query in the Query tab to generate traces.")

# ── Evaluation Tab ────────────────────────────────────────────────────────────
with tab_eval:
    st.markdown("### 📊 RAGAS Evaluation Metrics")
    st.markdown("Measures answer quality on a golden dataset of 5 curated Q&A pairs.")

    eval_results_path = os.path.join(os.path.dirname(__file__), "evaluation", "eval_results.json")

    if os.path.exists(eval_results_path):
        with open(eval_results_path) as f:
            scores = json.load(f)

        c1, c2, c3, c4 = st.columns(4)
        for col, (metric, score) in zip([c1, c2, c3, c4], scores.items()):
            color = "#3fb950" if score >= 0.8 else "#d29922" if score >= 0.65 else "#f85149"
            col.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:{color}">{score:.3f}</div>
                <div class="metric-label">{metric.replace('_', ' ').title()}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.info("Run `python main.py --eval` from the terminal to refresh evaluation scores.")
    else:
        st.info("No evaluation results yet. Run RAGAS evaluation with:")
        st.code("python main.py --eval", language="bash")

    st.markdown("### 📝 Golden Q&A Dataset")
    from evaluation.run_eval import GOLDEN_DATASET
    for i, item in enumerate(GOLDEN_DATASET, 1):
        with st.expander(f"Q{i}: {item['question'][:70]}..."):
            st.markdown(f"**Question:** {item['question']}")
            st.markdown(f"**Expected Answer:** {item['ground_truth']}")
