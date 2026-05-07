"""
LCIA — Constants & Configuration
=================================
Central configuration module for thresholds, labels, colors,
supported file types, and application metadata.
"""

from typing import Dict, List

# ──────────────────────────────────────────────
# Risk Thresholds (similarity percentage ranges)
# ──────────────────────────────────────────────
RISK_THRESHOLDS: Dict[str, tuple[int, int]] = {
    "LOW": (0, 20),
    "MEDIUM": (21, 40),
    "HIGH": (41, 70),
    "CRITICAL": (71, 100),
}

# ──────────────────────────────────────────────
# Risk Colors (hex values for visualizations)
# ──────────────────────────────────────────────
RISK_COLORS: Dict[str, str] = {
    "LOW": "#2ecc71",       # green
    "MEDIUM": "#f1c40f",    # yellow
    "HIGH": "#e67e22",      # orange
    "CRITICAL": "#e74c3c",  # red
}

# ──────────────────────────────────────────────
# Risk Labels (with emoji indicators)
# ──────────────────────────────────────────────
RISK_LABELS: Dict[str, str] = {
    "LOW": "🟢 Low",
    "MEDIUM": "🟡 Medium",
    "HIGH": "🟠 High",
    "CRITICAL": "🔴 Critical",
}

# ──────────────────────────────────────────────
# Supported File Extensions
# ──────────────────────────────────────────────
SUPPORTED_EXTENSIONS: List[str] = [
    ".py",    # Python
    ".java",  # Java
    ".js",    # JavaScript
    ".ts",    # TypeScript
    ".cpp",   # C++
    ".c",     # C
    ".cs",    # C#
]

# ──────────────────────────────────────────────
# File Upload Constraints
# ──────────────────────────────────────────────
MAX_FILE_SIZE_MB: int = 10

# ──────────────────────────────────────────────
# Application Metadata
# ──────────────────────────────────────────────
APP_TITLE: str = "LCIA — Lexical Code Integrity Analyzer"
APP_DESCRIPTION: str = (
    "Upload your codebase files and analyze them against each other. "
    "LCIA computes pairwise TF-IDF cosine similarity across all uploaded files, "
    "assigns risk levels, and generates a comprehensive report with interactive "
    "charts, statistics, and a downloadable PDF."
)
