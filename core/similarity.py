"""
LCIA — Similarity Calculator
==============================
Computes pairwise cosine similarity between TF-IDF–vectorised code files
and packages the results into structured, inspection-friendly objects.

Cosine Similarity Primer
-------------------------
Cosine similarity measures the *angle* between two vectors, ignoring
their magnitude.  For TF-IDF vectors **A** and **B**:

    cos(A, B) = (A · B) / (‖A‖ × ‖B‖)

* **1.0** → identical token distributions (likely copy-paste).
* **0.0** → no shared tokens whatsoever.

We scale the raw ``[0, 1]`` score to a **percentage** ``[0, 100]``
for user-friendly display and risk classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from utils.constants import RISK_THRESHOLDS


# ──────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────

@dataclass
class FilePair:
    """A single pairwise comparison between two files.

    Attributes:
        file_a:           Name of the first file.
        file_b:           Name of the second file.
        similarity_score: Raw cosine similarity in ``[0.0, 1.0]``.
        similarity_pct:   Similarity as a percentage in ``[0.0, 100.0]``.
        risk_level:       One of ``LOW``, ``MEDIUM``, ``HIGH``, ``CRITICAL``.
    """

    file_a: str
    file_b: str
    similarity_score: float
    similarity_pct: float
    risk_level: str


@dataclass
class SimilarityMatrix:
    """Full similarity analysis output for a corpus of files.

    Attributes:
        filenames: Ordered list of file names (row / column labels).
        matrix:    NumPy array of shape ``(n, n)`` with values in
                   ``[0, 100]`` (percentage scale).
        pairs:     Every unique ``(i < j)`` pair as a :class:`FilePair`.
        df:        Pandas DataFrame mirror of ``matrix``, labelled with
                   ``filenames`` for easy display.
    """

    filenames: List[str]
    matrix: np.ndarray
    pairs: List[FilePair] = field(default_factory=list)
    df: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())


# ──────────────────────────────────────────────
# Helper — risk classification
# ──────────────────────────────────────────────

def _classify_risk(similarity_pct: float) -> str:
    """Map a similarity percentage to a risk label.

    Uses the thresholds defined in :mod:`utils.constants`.

    Args:
        similarity_pct: Similarity value in ``[0, 100]``.

    Returns:
        Risk level string: ``"LOW"``, ``"MEDIUM"``, ``"HIGH"``, or
        ``"CRITICAL"``.
    """
    for level, (low, high) in RISK_THRESHOLDS.items():
        if low <= similarity_pct <= high:
            return level
    # Fallback (should never trigger with well-formed thresholds)
    return "CRITICAL" if similarity_pct > 70 else "LOW"


# ──────────────────────────────────────────────
# Calculator
# ──────────────────────────────────────────────

class SimilarityCalculator:
    """Stateless utility that builds similarity matrices and extracts insights."""

    # ── primary computation ─────────────────────────────────────

    @staticmethod
    def compute_similarity_matrix(
        tfidf_matrix: np.ndarray,
        filenames: List[str],
    ) -> SimilarityMatrix:
        """Compute the full pairwise cosine-similarity matrix.

        Args:
            tfidf_matrix: Dense array of shape ``(n_files, n_features)``
                produced by :meth:`CodeVectorizer.fit_transform`.
            filenames: File names matching the rows of *tfidf_matrix*.

        Returns:
            A :class:`SimilarityMatrix` containing the percentage-scaled
            matrix, its DataFrame representation, and every unique
            file-pair with an assigned risk level.

        Raises:
            ValueError: If *filenames* length does not match the number
                of rows in *tfidf_matrix*.
        """
        n_files = tfidf_matrix.shape[0]

        if len(filenames) != n_files:
            raise ValueError(
                f"filenames length ({len(filenames)}) does not match "
                f"tfidf_matrix row count ({n_files})."
            )

        # --- Edge case: single file (no pairs to compare) -----------
        if n_files < 2:
            matrix_pct = np.array([[100.0]])
            df = pd.DataFrame(
                matrix_pct, index=filenames, columns=filenames
            )
            return SimilarityMatrix(
                filenames=filenames,
                matrix=matrix_pct,
                pairs=[],
                df=df,
            )

        # --- Edge case: zero-width feature matrix -------------------
        if tfidf_matrix.shape[1] == 0:
            matrix_pct = np.zeros((n_files, n_files))
            np.fill_diagonal(matrix_pct, 100.0)
            df = pd.DataFrame(
                matrix_pct, index=filenames, columns=filenames
            )
            return SimilarityMatrix(
                filenames=filenames,
                matrix=matrix_pct,
                pairs=[
                    FilePair(
                        file_a=filenames[i],
                        file_b=filenames[j],
                        similarity_score=0.0,
                        similarity_pct=0.0,
                        risk_level="LOW",
                    )
                    for i in range(n_files)
                    for j in range(i + 1, n_files)
                ],
                df=df,
            )

        # --- Standard path ------------------------------------------
        # sklearn's cosine_similarity returns values in [-1, 1] for
        # general vectors, but TF-IDF vectors are non-negative so the
        # result is always in [0, 1].  We clip just in case.
        raw_matrix = cosine_similarity(tfidf_matrix)
        raw_matrix = np.clip(raw_matrix, 0.0, 1.0)

        # Scale to percentage
        matrix_pct = raw_matrix * 100.0

        # Diagonal = 100% (file vs itself)
        np.fill_diagonal(matrix_pct, 100.0)

        # Pandas DataFrame for labelled display
        df = pd.DataFrame(matrix_pct, index=filenames, columns=filenames)

        # Build unique pairs (i < j) — no duplicates, no self-pairs
        pairs: List[FilePair] = []
        for i in range(n_files):
            for j in range(i + 1, n_files):
                score = raw_matrix[i, j]
                pct = float(matrix_pct[i, j])
                pairs.append(
                    FilePair(
                        file_a=filenames[i],
                        file_b=filenames[j],
                        similarity_score=float(score),
                        similarity_pct=round(pct, 2),
                        risk_level=_classify_risk(pct),
                    )
                )

        return SimilarityMatrix(
            filenames=filenames,
            matrix=matrix_pct,
            pairs=pairs,
            df=df,
        )

    # ── filtering ───────────────────────────────────────────────

    @staticmethod
    def get_high_risk_pairs(
        matrix: SimilarityMatrix,
        threshold: float = 40.0,
    ) -> List[FilePair]:
        """Return file pairs whose similarity exceeds *threshold*.

        Args:
            matrix:    A :class:`SimilarityMatrix` (from
                       :meth:`compute_similarity_matrix`).
            threshold: Minimum similarity percentage to include
                       (exclusive).  Default ``40.0``.

        Returns:
            List of :class:`FilePair` objects sorted **descending** by
            ``similarity_pct``.
        """
        flagged = [p for p in matrix.pairs if p.similarity_pct > threshold]
        flagged.sort(key=lambda p: p.similarity_pct, reverse=True)
        return flagged

    # ── summary statistics ──────────────────────────────────────

    @staticmethod
    def get_summary_stats(matrix: SimilarityMatrix) -> Dict:
        """Compute aggregate statistics across all unique file pairs.

        Args:
            matrix: A :class:`SimilarityMatrix`.

        Returns:
            A dictionary with the following keys:

            ============== ================================================
            Key            Description
            ============== ================================================
            total_files    Number of files in the corpus.
            total_pairs    Number of unique ``(i < j)`` pairs.
            avg_similarity Mean similarity (%) across all pairs.
            max_similarity Highest similarity (%) (excl. self-comparisons).
            min_similarity Lowest similarity (%) across all pairs.
            high_risk_count  Pairs with similarity > 70 %.
            medium_risk_count  Pairs with 40 < similarity ≤ 70 %.
            low_risk_count     Pairs with similarity ≤ 40 %.
            most_similar_pair  ``(file_a, file_b, pct)`` of highest pair.
            least_similar_pair ``(file_a, file_b, pct)`` of lowest pair.
            ============== ================================================

            If there are **no pairs** (e.g. single file uploaded),
            numeric values default to ``0`` / ``0.0`` and pair tuples to
            ``("N/A", "N/A", 0.0)``.
        """
        pairs = matrix.pairs
        n_files = len(matrix.filenames)
        n_pairs = len(pairs)

        # --- No pairs (single file or empty) -----------------------
        if n_pairs == 0:
            return {
                "total_files": n_files,
                "total_pairs": 0,
                "avg_similarity": 0.0,
                "max_similarity": 0.0,
                "min_similarity": 0.0,
                "high_risk_count": 0,
                "medium_risk_count": 0,
                "low_risk_count": 0,
                "most_similar_pair": ("N/A", "N/A", 0.0),
                "least_similar_pair": ("N/A", "N/A", 0.0),
            }

        pcts = [p.similarity_pct for p in pairs]

        avg_sim = float(np.mean(pcts))
        max_sim = float(np.max(pcts))
        min_sim = float(np.min(pcts))

        high_risk = sum(1 for pct in pcts if pct > 70)
        medium_risk = sum(1 for pct in pcts if 40 < pct <= 70)
        low_risk = sum(1 for pct in pcts if pct <= 40)

        most = max(pairs, key=lambda p: p.similarity_pct)
        least = min(pairs, key=lambda p: p.similarity_pct)

        return {
            "total_files": n_files,
            "total_pairs": n_pairs,
            "avg_similarity": round(avg_sim, 2),
            "max_similarity": round(max_sim, 2),
            "min_similarity": round(min_sim, 2),
            "high_risk_count": high_risk,
            "medium_risk_count": medium_risk,
            "low_risk_count": low_risk,
            "most_similar_pair": (
                most.file_a,
                most.file_b,
                most.similarity_pct,
            ),
            "least_similar_pair": (
                least.file_a,
                least.file_b,
                least.similarity_pct,
            ),
        }
