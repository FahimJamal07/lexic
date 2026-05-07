"""
LCIA — Plagiarism Detector
============================
Risk assessment, per-file reporting, and overall corpus analysis.

This module sits on top of the similarity results and converts raw
numbers into actionable risk reports with human-readable summaries
and recommendations.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from core.similarity import FilePair, SimilarityMatrix
from utils.constants import RISK_COLORS, RISK_LABELS, RISK_THRESHOLDS


# ──────────────────────────────────────────────
# Risk severity ordering (for "worst" comparisons)
# ──────────────────────────────────────────────

_RISK_SEVERITY: Dict[str, int] = {
    "LOW": 0,
    "MEDIUM": 1,
    "HIGH": 2,
    "CRITICAL": 3,
}


class PlagiarismDetector:
    """Converts similarity metrics into risk assessments and reports."""

    # ── single-value risk helpers ───────────────────────────────

    @staticmethod
    def assess_risk(similarity_pct: float) -> str:
        """Classify a similarity percentage into a risk level.

        Args:
            similarity_pct: Similarity value in ``[0, 100]``.

        Returns:
            One of ``"LOW"``, ``"MEDIUM"``, ``"HIGH"``, ``"CRITICAL"``.
        """
        for level, (low, high) in RISK_THRESHOLDS.items():
            if low <= similarity_pct <= high:
                return level
        return "CRITICAL" if similarity_pct > 70 else "LOW"

    @staticmethod
    def get_risk_color(risk_level: str) -> str:
        """Return the hex colour associated with a risk level.

        Args:
            risk_level: One of ``"LOW"``, ``"MEDIUM"``, ``"HIGH"``,
                ``"CRITICAL"``.

        Returns:
            Hex colour string (e.g. ``"#e74c3c"``).  Falls back to
            grey (``"#95a5a6"``) for unknown levels.
        """
        return RISK_COLORS.get(risk_level, "#95a5a6")

    @staticmethod
    def get_risk_label(risk_level: str) -> str:
        """Return the emoji-decorated label for a risk level.

        Args:
            risk_level: One of ``"LOW"``, ``"MEDIUM"``, ``"HIGH"``,
                ``"CRITICAL"``.

        Returns:
            Label string such as ``"🔴 Critical"``.
        """
        return RISK_LABELS.get(risk_level, risk_level)

    # ── per-file report ─────────────────────────────────────────

    @staticmethod
    def generate_file_risk_report(
        filename: str,
        pairs: List[FilePair],
    ) -> Dict:
        """Generate a risk report for a single file.

        Filters *pairs* to those involving *filename*, then computes
        worst-case and average similarity to determine the file's
        overall risk posture.

        Args:
            filename: The file to report on.
            pairs:    All :class:`FilePair` objects from the similarity
                      matrix (typically ``SimilarityMatrix.pairs``).

        Returns:
            A dictionary with:

            =============== =============================================
            Key             Description
            =============== =============================================
            filename        The file being assessed.
            max_similarity  Highest similarity (%) with any other file.
            avg_similarity  Mean similarity (%) across all partners.
            risk_level      Risk level derived from *max_similarity*.
            flagged_pairs   Pairs where similarity > 40 %.
            is_suspicious   ``True`` when *max_similarity* > 70 %.
            =============== =============================================

            If the file has no matching pairs the report returns safe
            defaults (0 % similarity, ``"LOW"`` risk).
        """
        # Collect pairs that involve this file
        relevant: List[FilePair] = [
            p for p in pairs
            if p.file_a == filename or p.file_b == filename
        ]

        if not relevant:
            return {
                "filename": filename,
                "max_similarity": 0.0,
                "avg_similarity": 0.0,
                "risk_level": "LOW",
                "flagged_pairs": [],
                "is_suspicious": False,
            }

        pcts = [p.similarity_pct for p in relevant]
        max_sim = max(pcts)
        avg_sim = round(sum(pcts) / len(pcts), 2)

        flagged = [p for p in relevant if p.similarity_pct > 40]
        flagged.sort(key=lambda p: p.similarity_pct, reverse=True)

        risk = PlagiarismDetector.assess_risk(max_sim)

        return {
            "filename": filename,
            "max_similarity": round(max_sim, 2),
            "avg_similarity": avg_sim,
            "risk_level": risk,
            "flagged_pairs": flagged,
            "is_suspicious": max_sim > 70,
        }

    # ── overall corpus report ───────────────────────────────────

    @staticmethod
    def generate_overall_report(
        matrix: SimilarityMatrix,
        file_contents: Optional[list] = None,
    ) -> Dict:
        """Generate a comprehensive, human-readable corpus report.

        Args:
            matrix:        The :class:`SimilarityMatrix` produced by
                           :meth:`SimilarityCalculator.compute_similarity_matrix`.
            file_contents: Optional list of :class:`FileContent` objects
                           (currently unused but reserved for future
                           enrichment such as per-language breakdowns).

        Returns:
            A dictionary with:

            ===================== ==========================================
            Key                   Description
            ===================== ==========================================
            overall_risk          Worst risk level across all pairs.
            total_suspicious_pairs  Pairs with similarity > 70 %.
            suspicious_files      Filenames appearing in any > 70 % pair.
            clean_files           Filenames with no pair above 40 %.
            summary_text          Human-readable paragraph of findings.
            recommendations       Actionable suggestions per risk level.
            ===================== ==========================================
        """
        pairs = matrix.pairs
        filenames = matrix.filenames

        # ── overall risk (worst across all pairs) ──────────────
        if not pairs:
            overall_risk = "LOW"
        else:
            overall_risk = max(
                (p.risk_level for p in pairs),
                key=lambda r: _RISK_SEVERITY.get(r, 0),
            )

        # ── suspicious vs clean files ──────────────────────────
        suspicious_files: List[str] = []
        flagged_file_set: set[str] = set()

        for p in pairs:
            if p.similarity_pct > 70:
                flagged_file_set.add(p.file_a)
                flagged_file_set.add(p.file_b)

        suspicious_files = sorted(flagged_file_set)

        # A file is "clean" if none of its pairs exceed 40 %
        files_above_40: set[str] = set()
        for p in pairs:
            if p.similarity_pct > 40:
                files_above_40.add(p.file_a)
                files_above_40.add(p.file_b)

        clean_files = sorted(
            f for f in filenames if f not in files_above_40
        )

        # ── counts ─────────────────────────────────────────────
        total_suspicious = sum(1 for p in pairs if p.similarity_pct > 70)

        # ── summary text ───────────────────────────────────────
        summary_text = _build_summary_text(
            total_files=len(filenames),
            total_pairs=len(pairs),
            total_suspicious=total_suspicious,
            suspicious_files=suspicious_files,
            clean_files=clean_files,
            overall_risk=overall_risk,
        )

        # ── recommendations ────────────────────────────────────
        recommendations = _build_recommendations(
            overall_risk=overall_risk,
            total_suspicious=total_suspicious,
            suspicious_files=suspicious_files,
        )

        return {
            "overall_risk": overall_risk,
            "total_suspicious_pairs": total_suspicious,
            "suspicious_files": suspicious_files,
            "clean_files": clean_files,
            "summary_text": summary_text,
            "recommendations": recommendations,
        }


# ──────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────

def _build_summary_text(
    total_files: int,
    total_pairs: int,
    total_suspicious: int,
    suspicious_files: List[str],
    clean_files: List[str],
    overall_risk: str,
) -> str:
    """Compose a human-readable summary paragraph."""

    if total_pairs == 0:
        return "No file pairs were available for analysis."

    lines: List[str] = []

    lines.append(
        f"Analyzed {total_files} files across {total_pairs} unique pair"
        f"{'s' if total_pairs != 1 else ''}."
    )

    if total_suspicious == 0:
        lines.append(
            "No highly suspicious pairs were detected. "
            "All file similarities are within acceptable thresholds."
        )
    else:
        lines.append(
            f"Found {total_suspicious} suspicious pair"
            f"{'s' if total_suspicious != 1 else ''} "
            f"with similarity above 70%."
        )

    if suspicious_files:
        names = ", ".join(suspicious_files)
        lines.append(f"Files flagged for review: {names}.")

    if clean_files:
        lines.append(
            f"{len(clean_files)} file{'s' if len(clean_files) != 1 else ''} "
            f"showed no significant similarity with others."
        )

    label = RISK_LABELS.get(overall_risk, overall_risk)
    lines.append(f"Overall risk assessment: {label}.")

    return " ".join(lines)


def _build_recommendations(
    overall_risk: str,
    total_suspicious: int,
    suspicious_files: List[str],
) -> List[str]:
    """Generate actionable recommendations based on risk findings."""

    recs: List[str] = []

    if overall_risk == "CRITICAL":
        recs.append(
            "🔴 CRITICAL: Multiple files show very high similarity (>70%). "
            "Immediate manual review is strongly recommended."
        )
        recs.append(
            "Compare the flagged files side-by-side to determine if "
            "the similarity is due to copy-paste, boilerplate, or "
            "legitimate shared utilities."
        )

    if overall_risk == "HIGH":
        recs.append(
            "🟠 HIGH: Some file pairs have significant overlap (41-70%). "
            "Review these pairs to assess whether refactoring or "
            "attribution is needed."
        )

    if overall_risk in ("CRITICAL", "HIGH") and suspicious_files:
        recs.append(
            "Consider extracting shared logic into a common module to "
            "reduce code duplication."
        )

    if overall_risk == "MEDIUM":
        recs.append(
            "🟡 MEDIUM: Moderate similarity detected. This may be "
            "normal for files in the same project, but a brief review "
            "is advisable."
        )

    if overall_risk == "LOW":
        recs.append(
            "🟢 LOW: All file pairs show low similarity. No immediate "
            "action required."
        )

    if total_suspicious == 0 and overall_risk != "LOW":
        recs.append(
            "While no pair exceeds the 70% critical threshold, some "
            "moderate similarity exists. Monitor as the codebase evolves."
        )

    recs.append(
        "Re-run this analysis periodically, especially after major "
        "code additions or refactoring."
    )

    return recs
