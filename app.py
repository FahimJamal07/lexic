"""
LCIA — Lexical Code Integrity Analyzer
========================================
Main Streamlit application entry point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from typing import List

import pandas as pd
import streamlit as st

from core.detector import PlagiarismDetector
from core.parser import CodeParser
from core.similarity import SimilarityCalculator
from core.vectorizer import CodeVectorizer
from report.charts import create_distribution_pie, create_heatmap, create_risk_bar_chart
from report.pdf_generator import PDFReportGenerator, generate_static_heatmap
from utils.constants import (
    APP_DESCRIPTION,
    APP_TITLE,
    RISK_COLORS,
    RISK_LABELS,
    SUPPORTED_EXTENSIONS,
)
from utils.file_handler import FileContent, get_file_stats, read_uploaded_files, validate_files
import hashlib
import time


# ─────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LCIA — Code Integrity Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────

def inject_custom_css() -> None:
    """Inject dark-themed custom CSS for a professional look."""
    st.markdown(
        """
        <style>
        /* ── Global ────────────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600&display=swap');

        html, body, [class*="st-"] {
            font-family: 'Outfit', sans-serif;
        }

        /* Protect Streamlit icons from being overridden by the global font */
        .st-emotion-cache-1wmy9hl, .material-symbols-rounded, .stIcon, [data-testid="stIconMaterial"] {
            font-family: 'Material Symbols Rounded' !important;
        }

        .stApp {
            background-color: #0e1117;
        }

        /* ── Hide Streamlit chrome ─────────────────── */
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}

        /* ── Accent colour tokens ──────────────────── */
        :root {
            --accent: #00d4ff;
            --accent-dim: rgba(0, 212, 255, 0.12);
            --surface: #161b22;
            --surface-hover: #1c232e;
            --border: #30363d;
            --tx-primary: #e6edf3;
            --tx-secondary: #b1bac4; /* Lightened for better visibility */
            --success: #2ecc71;
            --warning: #f1c40f;
            --danger: #e74c3c;
            --orange: #e67e22;
        }

        /* ── Metric / info cards ───────────────────── */
        .metric-card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.6rem 1.4rem;
            text-align: center;
            transition: border-color 0.25s, transform 0.2s;
        }
        .metric-card:hover {
            border-color: var(--accent);
            transform: translateY(-2px);
        }
        .metric-card .card-icon {
            font-size: 2.2rem;
            margin-bottom: 0.5rem;
        }
        .metric-card .card-title {
            color: var(--tx-primary);
            font-size: 1.05rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .metric-card .card-desc {
            color: var(--tx-secondary);
            font-size: 0.85rem;
            line-height: 1.45;
        }

        /* ── Hero section ──────────────────────────── */
        .hero-title {
            font-size: 2.6rem;
            font-weight: 800;
            background: linear-gradient(135deg, #00d4ff 0%, #7b2ff7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.3rem;
        }
        .hero-subtitle {
            color: var(--tx-secondary);
            font-size: 1.1rem;
            line-height: 1.6;
            max-width: 700px;
        }

        /* ── Risk badges ───────────────────────────── */
        .risk-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        .risk-low       { background: rgba(46,204,113,0.15); color: #2ecc71; }
        .risk-medium    { background: rgba(241,196,15,0.15); color: #f1c40f; }
        .risk-high      { background: rgba(230,126,34,0.15); color: #e67e22; }
        .risk-critical  { background: rgba(231,76,60,0.15);  color: #e74c3c; }

        /* ── Sidebar polish ────────────────────────── */
        section[data-testid="stSidebar"] {
            background-color: #0d1117;
            border-right: 1px solid var(--border);
        }
        .sidebar-title {
            font-size: 1.3rem;
            font-weight: 600;
            color: var(--accent);
            margin-bottom: 0.3rem;
            text-align: center;
        }
        .sidebar-desc {
            color: var(--tx-secondary);
            font-size: 0.85rem;
            line-height: 1.5;
            margin-bottom: 1rem;
            text-align: center;
        }

        /* ── File list in sidebar ──────────────────── */
        .file-item {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.55rem 0.8rem;
            margin-bottom: 0.4rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .file-item .fname {
            color: var(--tx-primary);
            font-size: 0.85rem;
            font-weight: 500;
        }
        .file-item .fmeta {
            color: var(--tx-secondary);
            font-size: 0.72rem;
        }

        /* ── Force Streamlit default text colors ───────── */
        .stApp { color: var(--tx-primary); }
        .stMarkdown p, .stText p, [data-testid="stMetricLabel"], [data-testid="stMetricValue"], label, .stMarkdown li {
            color: var(--tx-primary) !important;
            font-weight: 400;
        }
        [data-testid="stSidebar"] .stMarkdown p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] .stMarkdown li {
            color: var(--tx-secondary) !important;
            font-size: 0.88rem;
        }
        .stMarkdown strong, .stMarkdown b {
            font-weight: 600 !important;
            color: #ffffff !important;
        }

        /* ── Section dividers ──────────────────────── */
        .section-divider {
            border: none;
            border-top: 1px solid var(--border);
            margin: 1.5rem 0;
        }

        /* ── Data table tweaks ─────────────────────── */
        .stDataFrame {
            border-radius: 10px;
            overflow: hidden;
        }

        /* ── Run button ────────────────────────────── */
        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #00d4ff 0%, #7b2ff7 100%);
            color: #fff;
            font-weight: 700;
            border: none;
            padding: 0.65rem 1rem;
            border-radius: 8px;
            font-size: 1rem;
            letter-spacing: 0.02em;
            transition: opacity 0.2s, transform 0.15s;
        }
        .stButton > button:hover {
            opacity: 0.9;
            transform: translateY(-1px);
        }
        .stButton > button:disabled {
            opacity: 0.45;
            cursor: not-allowed;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────────────────────

def init_session_state() -> None:
    """Ensure all session-state keys exist with safe defaults."""
    defaults = {
        "analysis_results": None,
        "files_processed": [],
        "settings": {
            "threshold": 40,
            "remove_comments": True,
            "show_pair_table": True,
        },
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────

def render_sidebar() -> tuple[list | None, dict]:
    """Build the sidebar: file upload, settings, and run button.

    Returns:
        A tuple of ``(uploaded_files_raw, settings_dict)``.
        ``uploaded_files_raw`` is the raw Streamlit UploadedFile list
        (or ``None`` when nothing has been uploaded).
    """
    with st.sidebar:
        # -- branding ------------------------------------------------
        st.markdown('<p class="sidebar-title">🔍 LCIA</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="sidebar-desc">'
            "Lexical Code Integrity Analyzer — upload your codebase, "
            "detect similarity, and download a full report."
            "</p>",
            unsafe_allow_html=True,
        )
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # -- file uploader -------------------------------------------
        st.markdown("##### 📂 Upload Code Files")
        uploaded = st.file_uploader(
            "Select source files",
            type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
            help=f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
            label_visibility="collapsed",
        )
        
        # -- demo mode button ----------------------------------------
        st.markdown("<br>", unsafe_allow_html=True)
        demo_clicked = st.button("🎮 Load Demo Files", use_container_width=True)

        # -- file list preview ---------------------------------------
        if uploaded:
            st.markdown(f"**{len(uploaded)}** file{'s' if len(uploaded) != 1 else ''} selected")
            for f in uploaded:
                lang = CodeParser.detect_language(f.name, "")
                size_kb = f.size / 1024
                st.markdown(
                    f'<div class="file-item">'
                    f'<span class="fname">{f.name}</span>'
                    f'<span class="fmeta">{lang} · {size_kb:.1f} KB</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # -- analysis settings ---------------------------------------
        st.markdown("##### ⚙️ Analysis Settings")
        with st.expander("Configure", expanded=True):
            threshold = st.slider(
                "Similarity threshold (%)",
                min_value=0,
                max_value=100,
                value=st.session_state.settings["threshold"],
                step=5,
                help="Pairs above this threshold are flagged.",
            )
            remove_comments = st.toggle(
                "Remove comments before analysis",
                value=st.session_state.settings["remove_comments"],
            )
            show_pair_table = st.toggle(
                "Show detailed pair table",
                value=st.session_state.settings["show_pair_table"],
            )

        settings = {
            "threshold": threshold,
            "remove_comments": remove_comments,
            "show_pair_table": show_pair_table,
        }
        st.session_state.settings = settings

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # -- run button ----------------------------------------------
        file_count = len(uploaded) if uploaded else 0
        can_run = file_count >= 2

        if not can_run and file_count > 0:
            st.warning("Upload at least **2 files** to run analysis.")

        run_clicked = st.button(
            "🔍  Run Analysis",
            disabled=not can_run,
            use_container_width=True,
        )

        # -- how-it-works explainer ----------------------------------
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        with st.expander("ℹ️ How it works"):
            st.markdown(
                """
                1. **Upload** two or more source-code files.
                2. Code is **preprocessed** — comments and string
                   literals are stripped, whitespace normalised.
                3. Files are vectorised with **TF-IDF** (Term Frequency–
                   Inverse Document Frequency).
                4. **Cosine similarity** is computed for every pair.
                5. Each pair receives a **risk level** based on its
                   similarity score.
                6. Results are displayed as a heatmap, charts, and
                   downloadable **PDF report**.
                """
            )
            
        # ── About section ───────────────────────────────────────────
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown(
            """
            <div style="font-size:0.85rem; color:var(--tx-secondary); text-align: center;">
            <b>LCIA v1.0.0</b><br>
            Tech: TF-IDF + Cosine Similarity<br>
            <a href="https://github.com/placeholder/lcia" style="color:var(--accent); text-decoration: none;">View on GitHub</a>
            </div>
            """,
            unsafe_allow_html=True
        )

    return uploaded if uploaded else None, settings, run_clicked, demo_clicked


# ─────────────────────────────────────────────────────────────
# Hero Section
# ─────────────────────────────────────────────────────────────

def render_hero() -> None:
    """Display the hero banner with title and description."""
    st.markdown(
        f'<h1 class="hero-title">{APP_TITLE}</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p class="hero-subtitle">{APP_DESCRIPTION}</p>',
        unsafe_allow_html=True,
    )
    st.markdown("")  # spacer


# ─────────────────────────────────────────────────────────────
# Info Cards (pre-analysis)
# ─────────────────────────────────────────────────────────────

def render_info_cards() -> None:
    """Show three feature cards explaining the workflow."""
    cols = st.columns(3)

    cards = [
        {
            "icon": "📂",
            "title": "Upload Files",
            "desc": "Drop your source files (.py, .java, .js, .ts, .cpp, .c, .cs) "
                    "into the sidebar. All files are compared pairwise.",
        },
        {
            "icon": "⚡",
            "title": "Auto Analysis",
            "desc": "TF-IDF vectorisation and cosine similarity run instantly. "
                    "Every file is compared against every other file.",
        },
        {
            "icon": "📄",
            "title": "Download Report",
            "desc": "Get a full PDF with heatmaps, risk levels, bar charts, "
                    "and actionable recommendations.",
        },
    ]

    for col, card in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="card-icon">{card["icon"]}</div>
                    <div class="card-title">{card["title"]}</div>
                    <div class="card-desc">{card["desc"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────
# Uploaded Files Preview Table
# ─────────────────────────────────────────────────────────────

def render_file_preview(file_contents: List[FileContent]) -> None:
    """Render a table showing metadata for uploaded files."""
    st.markdown("### 📋 Uploaded Files")
    stats = [get_file_stats(f) for f in file_contents]
    df = pd.DataFrame(stats)
    df.columns = ["Filename", "Language", "Lines", "Size (KB)", "Words"]
    df.index = range(1, len(df) + 1)
    st.dataframe(df, use_container_width=True, height=min(400, 50 + 35 * len(df)))


# ─────────────────────────────────────────────────────────────
# Analysis Pipeline
# ─────────────────────────────────────────────────────────────

def run_analysis(
    file_contents: List[FileContent],
    settings: dict,
) -> dict:
    """Execute the full TF-IDF → similarity → risk pipeline.

    Args:
        file_contents: Decoded file objects from the uploader.
        settings:      User-selected analysis settings.

    A results dictionary stored in ``st.session_state``.
    """
    progress_bar = st.progress(0, text="Initializing...")
    
    vectorizer = CodeVectorizer()
    calculator = SimilarityCalculator()
    detector = PlagiarismDetector()
    parser = CodeParser()

    # -- Preprocessing -----------------------------------------------
    progress_bar.progress(10, text="Preprocessing files...")
    raw_texts = [f.content for f in file_contents]
    filenames = [f.filename for f in file_contents]

    # -- Vectorize & similarity --------------------------------------
    progress_bar.progress(30, text="Vectorizing with TF-IDF...")
    tfidf_matrix = _cached_vectorize(tuple(raw_texts))
    
    progress_bar.progress(50, text="Computing Cosine Similarity...")
    sim_matrix = calculator.compute_similarity_matrix(tfidf_matrix, filenames)

    # -- Risk reports ------------------------------------------------
    progress_bar.progress(70, text="Generating risk reports...")
    file_reports = [
        detector.generate_file_risk_report(fn, sim_matrix.pairs)
        for fn in filenames
    ]
    overall_report = detector.generate_overall_report(sim_matrix, file_contents)
    summary_stats = calculator.get_summary_stats(sim_matrix)
    high_risk_pairs = calculator.get_high_risk_pairs(
        sim_matrix, threshold=settings["threshold"]
    )

    # -- Structural analysis -----------------------------------------
    progress_bar.progress(85, text="Extracting code structures...")
    structures = [
        parser.extract_structure(fc.content, fc.language)
        for fc in file_contents
    ]

    # -- Top features per file ---------------------------------------
    progress_bar.progress(95, text="Extracting key features...")
    top_features = {}
    for idx, fn in enumerate(filenames):
        try:
            top_features[fn] = vectorizer.get_top_features(idx, top_n=10)
        except (IndexError, RuntimeError):
            top_features[fn] = []

    progress_bar.progress(100, text="Analysis complete!")
    time.sleep(0.5)
    progress_bar.empty()

    return {
        "sim_matrix": sim_matrix,
        "file_reports": file_reports,
        "overall_report": overall_report,
        "summary_stats": summary_stats,
        "high_risk_pairs": high_risk_pairs,
        "structures": structures,
        "top_features": top_features,
        "filenames": filenames,
        "file_contents": file_contents,
        "settings": settings,
    }


# ─────────────────────────────────────────────────────────────
# Results Display — Full Tabbed Dashboard
# ─────────────────────────────────────────────────────────────

def render_results(results: dict) -> None:
    """Render the complete analysis dashboard with tabs.

    Layout:
        * Top banner — risk status + 4 key metrics
        * Tabs — Heatmap · Charts · Pair Details · File Reports
    """
    overall = results["overall_report"]
    stats = results["summary_stats"]
    risk_level = overall["overall_risk"]
    risk_label = RISK_LABELS.get(risk_level, risk_level)
    risk_css = f"risk-{risk_level.lower()}"

    # ── overall risk banner ────────────────────────────────────
    st.markdown("---")
    if risk_level in ("CRITICAL", "HIGH"):
        st.error(f"**{risk_label}** — {overall['summary_text']}")
    elif risk_level == "MEDIUM":
        st.warning(f"**{risk_label}** — {overall['summary_text']}")
    else:
        st.success(f"**{risk_label}** — {overall['summary_text']}")

    # ── key metrics row ───────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Files", stats["total_files"])
    with m2:
        st.metric("Total Pairs", stats["total_pairs"])
    with m3:
        st.metric(
            "Avg Similarity",
            f"{stats['avg_similarity']:.1f}%",
            delta=f"max {stats['max_similarity']:.1f}%",
            delta_color="inverse",
        )
    with m4:
        suspicious_count = overall["total_suspicious_pairs"]
        st.metric(
            "Suspicious Pairs",
            suspicious_count,
            delta=risk_label,
            delta_color="off",
        )

    st.markdown("")

    # ── PDF Report Download ───────────────────────────────────
    with st.spinner("Generating PDF report..."):
        try:
            heatmap_bytes = generate_static_heatmap(results["sim_matrix"])
            pdf_bytes = PDFReportGenerator.generate_report(
                analysis_results=results,
                similarity_matrix=results["sim_matrix"],
                file_contents=results["file_contents"],
                heatmap_img_bytes=heatmap_bytes,
            )
            
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="📄 Download Full Report (PDF)",
                data=pdf_bytes,
                file_name=f"LCIA_Report_{timestamp}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Failed to generate PDF: {e}")

    st.markdown("")

    # ── tabs ──────────────────────────────────────────────────
    tab_heatmap, tab_charts, tab_pairs, tab_files = st.tabs(
        ["📊 Heatmap", "📈 Charts", "📋 Pair Details", "📁 File Reports"]
    )

    # ── TAB 1 — Heatmap ───────────────────────────────────────
    with tab_heatmap:
        _render_tab_heatmap(results, stats)

    # ── TAB 2 — Charts ────────────────────────────────────────
    with tab_charts:
        _render_tab_charts(results, stats)

    # ── TAB 3 — Pair Details ──────────────────────────────────
    with tab_pairs:
        _render_tab_pair_details(results)

    # ── TAB 4 — File Reports ──────────────────────────────────
    with tab_files:
        _render_tab_file_reports(results)

    # ── recommendations footer ────────────────────────────────
    st.markdown("---")
    st.markdown("#### 💡 Recommendations")
    for rec in overall["recommendations"]:
        st.markdown(f"- {rec}")


# ─────────────────────────────────────────────────────────────
# Tab renderers (private)
# ─────────────────────────────────────────────────────────────

def _render_tab_heatmap(results: dict, stats: dict) -> None:
    """Tab 1 — Interactive similarity heatmap."""
    fig = create_heatmap(results["sim_matrix"].df)
    st.plotly_chart(fig, use_container_width=True)

    # Highest-similarity callout
    most = stats["most_similar_pair"]
    if most[0] != "N/A":
        st.markdown(
            f"🔥 **Highest similarity:** `{most[0]}` vs `{most[1]}` "
            f"at **{most[2]:.1f}%**"
        )
    least = stats["least_similar_pair"]
    if least[0] != "N/A":
        st.markdown(
            f"✅ **Lowest similarity:** `{least[0]}` vs `{least[1]}` "
            f"at **{least[2]:.1f}%**"
        )


def _render_tab_charts(results: dict, stats: dict) -> None:
    """Tab 2 — Bar chart + pie chart side by side."""
    col_bar, col_pie = st.columns([3, 2])

    with col_bar:
        bar_fig = create_risk_bar_chart(results["file_reports"])
        st.plotly_chart(bar_fig, use_container_width=True)

    with col_pie:
        pie_fig = create_distribution_pie(stats)
        st.plotly_chart(pie_fig, use_container_width=True)


def _render_tab_pair_details(results: dict) -> None:
    """Tab 3 — Filterable pair table with CSV download."""
    all_pairs = results["sim_matrix"].pairs

    if not all_pairs:
        st.info("No pairs to display.")
        return

    # Filter slider
    min_sim = st.slider(
        "Show pairs with similarity ≥",
        min_value=0,
        max_value=100,
        value=0,
        step=5,
        key="pair_filter_slider",
    )

    filtered = [p for p in all_pairs if p.similarity_pct >= min_sim]
    filtered.sort(key=lambda p: p.similarity_pct, reverse=True)

    if not filtered:
        st.info("No pairs match the current filter.")
        return

    # Build dataframe
    pair_rows = []
    for p in filtered:
        pair_rows.append(
            {
                "File A": p.file_a,
                "File B": p.file_b,
                "Similarity (%)": p.similarity_pct,
                "Risk Level": RISK_LABELS.get(p.risk_level, p.risk_level),
            }
        )

    df = pd.DataFrame(pair_rows)
    df.index = range(1, len(df) + 1)

    st.markdown(f"Showing **{len(filtered)}** of {len(all_pairs)} pairs")

    # Colour-coded display
    def _color_risk(val: str) -> str:
        """Apply background colour to risk cells."""
        for level, label in RISK_LABELS.items():
            if label in str(val):
                color = RISK_COLORS.get(level, "#95a5a6")
                return f"background-color: {color}22; color: {color}; font-weight: 600;"
        return ""

    styled = df.style.map(_color_risk, subset=["Risk Level"])
    st.dataframe(styled, use_container_width=True, height=min(600, 50 + 35 * len(df)))

    # CSV download
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️  Download as CSV",
        data=csv,
        file_name="lcia_pair_details.csv",
        mime="text/csv",
    )


def _render_tab_file_reports(results: dict) -> None:
    """Tab 4 — Expandable per-file risk cards."""
    for report in results["file_reports"]:
        risk = report["risk_level"]
        label = RISK_LABELS.get(risk, risk)
        color = RISK_COLORS.get(risk, "#95a5a6")
        risk_css = f"risk-{risk.lower()}"

        with st.expander(
            f"{report['filename']}  —  {label}  ·  max {report['max_similarity']:.1f}%",
            expanded=report["is_suspicious"],
        ):
            # Metrics row
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Max Similarity", f"{report['max_similarity']:.1f}%")
            with c2:
                st.metric("Avg Similarity", f"{report['avg_similarity']:.1f}%")
            with c3:
                st.markdown(
                    f'<div style="padding-top:0.5rem;">'
                    f'<span class="risk-badge {risk_css}" '
                    f'style="font-size:0.95rem;">{label}</span></div>',
                    unsafe_allow_html=True,
                )

            # Flagged pairs list
            flagged = report["flagged_pairs"]
            if flagged:
                st.markdown("**Flagged pairs:**")
                for p in flagged:
                    partner = p.file_b if p.file_a == report["filename"] else p.file_a
                    p_label = RISK_LABELS.get(p.risk_level, p.risk_level)
                    st.markdown(
                        f"- `{partner}` — **{p.similarity_pct:.1f}%** {p_label}"
                    )
            else:
                st.success("No flagged pairs for this file.")

            # Top features
            top_feats = results["top_features"].get(report["filename"], [])
            if top_feats:
                st.markdown("**Top distinctive tokens:**")
                feat_str = ", ".join(
                    f"`{tok}` ({score:.3f})" for tok, score in top_feats[:7]
                )
                st.markdown(feat_str)


# ─────────────────────────────────────────────────────────────
# Cache Helpers
# ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _cached_vectorize(raw_texts: Tuple[str]) -> "np.ndarray":
    """Cache the TF-IDF vectorization step."""
    vec = CodeVectorizer()
    return vec.fit_transform(list(raw_texts))


def _get_demo_files() -> List[FileContent]:
    """Return synthetic files for demo mode."""
    return [
        FileContent(
            filename="auth.py",
            content="def login(user, pwd):\n    if verify(user, pwd):\n        return True\n    return False\n",
            language="Python",
            size_bytes=80,
            lines=4
        ),
        FileContent(
            filename="auth_copy.py",
            content="def authenticate(username, password):\n    # copied logic\n    if verify(username, password):\n        return True\n    return False\n",
            language="Python",
            size_bytes=100,
            lines=5
        ),
        FileContent(
            filename="utils.py",
            content="def clean_string(s):\n    return s.strip().lower()\n\ndef get_db():\n    return db_conn\n",
            language="Python",
            size_bytes=80,
            lines=4
        )
    ]


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main() -> None:
    """Application entry point."""
    inject_custom_css()
    init_session_state()

    # Sidebar
    uploaded_raw, settings, run_clicked, demo_clicked = render_sidebar()

    # Hero
    if st.session_state.get("is_demo", False):
        st.markdown("<h4 style='color: var(--accent); text-align: center;'>🎮 Demo Mode</h4>", unsafe_allow_html=True)
    render_hero()

    # Process uploaded files
    file_contents: List[FileContent] = []
    
    if demo_clicked:
        file_contents = _get_demo_files()
        run_clicked = True
        st.session_state.is_demo = True
    elif uploaded_raw:
        st.session_state.is_demo = False
        is_valid, error_msg = validate_files(uploaded_raw)
        if not is_valid:
            st.error(error_msg)
        else:
            file_contents = read_uploaded_files(uploaded_raw)

    # Run analysis when button pressed
    if run_clicked and file_contents:
        if len(file_contents) < 2:
            st.error("At least 2 files are required for analysis.")
        else:
            try:
                with st.spinner("🔍 Analyzing codebase..."):
                    results = run_analysis(file_contents, settings)
                    st.session_state.analysis_results = results
                    st.session_state.files_processed = [f.filename for f in file_contents]
                st.success("✅ Analysis completed successfully!")
            except Exception as e:
                st.error(f"❌ An error occurred during analysis: {str(e)}")
                # Show full traceback only in development/debug
                # st.exception(e)

    # Display results or preview
    if st.session_state.analysis_results is not None:
        render_results(st.session_state.analysis_results)
    elif file_contents:
        render_info_cards()
        st.markdown("")
        render_file_preview(file_contents)
    else:
        render_info_cards()


if __name__ == "__main__":
    main()
