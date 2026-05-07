"""
LCIA — Chart Generation
=========================
Plotly-based visualisations for code similarity analysis results.

All charts use the ``plotly_dark`` template and a colour palette
consistent with the application's dark UI theme.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go

from utils.constants import RISK_COLORS, RISK_LABELS


# ──────────────────────────────────────────────
# Shared layout defaults
# ──────────────────────────────────────────────

_DARK_BG = "#0e1117"
_SURFACE = "#161b22"
_BORDER = "#30363d"
_TEXT_PRIMARY = "#e6edf3"
_TEXT_SECONDARY = "#8b949e"
_FONT_FAMILY = "Inter, sans-serif"

_BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=_DARK_BG,
    plot_bgcolor=_SURFACE,
    font=dict(family=_FONT_FAMILY, color=_TEXT_PRIMARY, size=13),
    margin=dict(l=20, r=20, t=60, b=20),
)


def _truncate(name: str, max_len: int = 20) -> str:
    """Shorten a filename for axis labels."""
    return name if len(name) <= max_len else name[: max_len - 1] + "…"


# ──────────────────────────────────────────────
# 1. Similarity Heatmap
# ──────────────────────────────────────────────

def create_heatmap(similarity_df: pd.DataFrame) -> go.Figure:
    """Build an interactive heatmap of pairwise code similarity.

    Colour scale mirrors the risk thresholds:
        * **Green** (0 %) → low similarity
        * **Yellow** (40 %) → moderate
        * **Orange** (70 %) → high
        * **Red** (100 %) → near-identical

    Args:
        similarity_df: Square DataFrame with filenames as both index
            and columns, values in ``[0, 100]``.

    Returns:
        A Plotly ``Figure`` ready for ``st.plotly_chart()``.
    """
    labels = [_truncate(n) for n in similarity_df.columns]
    z_values = similarity_df.values

    # Build custom hover text
    n = len(labels)
    hover_text = [
        [
            f"{similarity_df.index[i]} vs {similarity_df.columns[j]}: "
            f"{z_values[i][j]:.1f}% similar"
            for j in range(n)
        ]
        for i in range(n)
    ]

    colorscale = [
        [0.00, RISK_COLORS["LOW"]],       # green
        [0.40, RISK_COLORS["MEDIUM"]],     # yellow
        [0.70, RISK_COLORS["HIGH"]],       # orange
        [1.00, RISK_COLORS["CRITICAL"]],   # red
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_values,
            x=labels,
            y=labels,
            text=z_values,
            texttemplate="%{z:.1f}%",
            textfont=dict(size=11, color="#fff"),
            hovertext=hover_text,
            hovertemplate="%{hovertext}<extra></extra>",
            colorscale=colorscale,
            zmin=0,
            zmax=100,
            colorbar=dict(
                title=dict(text="Similarity %", font=dict(size=12)),
                ticksuffix="%",
                thickness=14,
                len=0.85,
                outlinewidth=0,
            ),
        )
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="Pairwise Code Similarity Matrix", x=0.5, font=dict(size=18)),
        xaxis=dict(
            tickangle=-45,
            tickfont=dict(size=11),
            side="bottom",
            gridcolor=_BORDER,
        ),
        yaxis=dict(
            tickfont=dict(size=11),
            autorange="reversed",
            gridcolor=_BORDER,
        ),
        height=max(400, 80 * n),
        width=max(500, 80 * n),
    )

    # Square aspect
    fig.update_yaxes(scaleanchor="x", scaleratio=1)

    return fig


# ──────────────────────────────────────────────
# 2. Risk Bar Chart (per-file max similarity)
# ──────────────────────────────────────────────

def create_risk_bar_chart(file_reports: List[Dict]) -> go.Figure:
    """Horizontal bar chart showing each file's max similarity.

    Bars are coloured by risk level and sorted descending.
    Vertical reference lines mark the 40 % and 70 % thresholds.

    Args:
        file_reports: List of dicts from
            :meth:`PlagiarismDetector.generate_file_risk_report`.

    Returns:
        A Plotly ``Figure``.
    """
    # Sort descending by max_similarity
    sorted_reports = sorted(file_reports, key=lambda r: r["max_similarity"])

    filenames = [_truncate(r["filename"]) for r in sorted_reports]
    similarities = [r["max_similarity"] for r in sorted_reports]
    colors = [RISK_COLORS.get(r["risk_level"], "#95a5a6") for r in sorted_reports]
    risk_labels = [
        RISK_LABELS.get(r["risk_level"], r["risk_level"]) for r in sorted_reports
    ]

    fig = go.Figure(
        data=go.Bar(
            x=similarities,
            y=filenames,
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(width=0),
            ),
            text=[f"{s:.1f}%" for s in similarities],
            textposition="outside",
            textfont=dict(size=11, color=_TEXT_PRIMARY),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Max similarity: %{x:.1f}%<br>"
                "<extra></extra>"
            ),
        )
    )

    # Threshold reference lines
    for pct, color, label in [
        (40, RISK_COLORS["MEDIUM"], "Medium threshold"),
        (70, RISK_COLORS["HIGH"], "High threshold"),
    ]:
        fig.add_vline(
            x=pct,
            line=dict(color=color, width=1.5, dash="dash"),
            annotation=dict(
                text=label,
                font=dict(size=10, color=color),
                yshift=10,
            ),
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="Max Similarity per File", x=0.5, font=dict(size=18)),
        xaxis=dict(
            title="Max Similarity (%)",
            range=[0, 110],
            gridcolor=_BORDER,
            zeroline=False,
        ),
        yaxis=dict(
            title="",
            tickfont=dict(size=11),
            gridcolor=_BORDER,
        ),
        height=max(350, 45 * len(file_reports)),
        showlegend=False,
    )

    return fig


# ──────────────────────────────────────────────
# 3. Risk Distribution Pie Chart
# ──────────────────────────────────────────────

def create_distribution_pie(summary_stats: Dict) -> go.Figure:
    """Pie chart showing the distribution of pairs across risk levels.

    Args:
        summary_stats: Dict from
            :meth:`SimilarityCalculator.get_summary_stats`.

    Returns:
        A Plotly ``Figure``.
    """
    levels = []
    counts = []
    colors = []

    mapping = [
        ("Low (0-40%)", summary_stats.get("low_risk_count", 0), RISK_COLORS["LOW"]),
        ("Medium (41-70%)", summary_stats.get("medium_risk_count", 0), RISK_COLORS["MEDIUM"]),
        ("High / Critical (>70%)", summary_stats.get("high_risk_count", 0), RISK_COLORS["CRITICAL"]),
    ]

    for label, count, color in mapping:
        if count > 0:
            levels.append(label)
            counts.append(count)
            colors.append(color)

    # Edge case: nothing to show
    if not counts:
        levels = ["No pairs"]
        counts = [1]
        colors = [_TEXT_SECONDARY]

    fig = go.Figure(
        data=go.Pie(
            labels=levels,
            values=counts,
            marker=dict(colors=colors, line=dict(color=_DARK_BG, width=2)),
            textinfo="label+value+percent",
            textfont=dict(size=12, color="#fff"),
            hovertemplate="<b>%{label}</b><br>Pairs: %{value}<br>%{percent}<extra></extra>",
            hole=0.45,
        )
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(text="Pair Risk Distribution", x=0.5, font=dict(size=18)),
        showlegend=True,
        legend=dict(
            font=dict(size=11, color=_TEXT_SECONDARY),
            orientation="h",
            yanchor="bottom",
            y=-0.15,
            xanchor="center",
            x=0.5,
        ),
        height=420,
    )

    return fig
