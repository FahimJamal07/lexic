"""
LCIA — Code Vectorizer
========================
Converts source-code files into numerical feature vectors using
**TF-IDF (Term Frequency–Inverse Document Frequency)**.

How TF-IDF works in this context
---------------------------------
1. **Term Frequency (TF)** — How often a token (identifier, keyword,
   operator) appears in a single file.  We use *sublinear TF*
   (``1 + log(tf)``) so that a token repeated 100× doesn't dominate
   one repeated 10×.

2. **Inverse Document Frequency (IDF)** — Down-weights tokens that
   appear in many files (e.g. ``import``, ``return``) and boosts tokens
   unique to a few files (custom function names, variable names).

3. **TF-IDF score** = TF × IDF.  High scores highlight tokens that are
   *distinctive* to a particular file — exactly what we need for
   plagiarism / similarity detection.

We also extract **bigrams** (pairs of consecutive tokens) so that
patterns like ``for i``, ``if result``, or ``return None`` contribute to
similarity, not just individual words.

Preprocessing
-------------
Before vectorization, code undergoes several cleaning steps:

* Single-line comments (``#``, ``//``) are stripped.
* Multi-line comments (``/* … */``) are removed.
* String literals are replaced with a generic ``STRING_TOKEN`` so that
  cosmetic string changes don't affect similarity.
* Whitespace is collapsed and text is lowercased.

Identifiers and keywords are **preserved** — they carry the structural
meaning that reveals genuine similarity.
"""

from __future__ import annotations

import re
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class CodeVectorizer:
    """TF-IDF vectorizer specialised for source-code analysis.

    Attributes:
        vectorizer: The underlying scikit-learn ``TfidfVectorizer``.
        fitted: Whether :meth:`fit_transform` has been called.
        corpus_texts: Preprocessed code strings stored after fitting.
    """

    # ── regex patterns (compiled once) ──────────────────────────
    _RE_MULTILINE_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
    _RE_SINGLELINE_COMMENT = re.compile(r"(#[^\n]*|//[^\n]*)")
    _RE_DOUBLE_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
    _RE_SINGLE_STRING = re.compile(r"'(?:\\.|[^'\\])*'")
    _RE_WHITESPACE = re.compile(r"\s+")

    _STRING_TOKEN = "STRING_TOKEN"

    def __init__(self) -> None:
        """Initialise the vectorizer with code-aware TF-IDF parameters.

        Parameters chosen for code analysis:
            * ``token_pattern`` — captures identifiers (``my_var``),
              bare numbers (``42``), and single-character operators
              (``+``, ``=``, ``{``).
            * ``ngram_range=(1, 2)`` — unigrams *and* bigrams so
              structural patterns like ``for i`` are captured.
            * ``sublinear_tf=True`` — applies ``1 + log(tf)`` to dampen
              the effect of very frequent tokens.
            * ``max_features=5000`` — keeps the feature space manageable
              while retaining enough discriminative tokens.
            * ``min_df=1`` — keep every token (small corpora need this).
        """
        self.vectorizer: TfidfVectorizer = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"[a-zA-Z_][a-zA-Z0-9_]*|[0-9]+|\S",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            max_features=5000,
        )
        self.fitted: bool = False
        self.corpus_texts: List[str] = []

    # ── preprocessing ───────────────────────────────────────────

    def preprocess_code(self, code: str) -> str:
        """Clean raw source code for TF-IDF vectorization.

        Processing pipeline (order matters):
            1. Remove multi-line comments  (``/* … */``)
            2. Remove single-line comments (``#`` / ``//``)
            3. Replace string literals with ``STRING_TOKEN``
            4. Lowercase everything
            5. Collapse whitespace

        Args:
            code: Raw source-code string.

        Returns:
            Cleaned, lowercased, whitespace-normalised code string.
            Returns an empty string if the input is empty or ``None``.
        """
        if not code or not code.strip():
            return ""

        text = code

        # 1. Multi-line comments:  /* ... */
        text = self._RE_MULTILINE_COMMENT.sub(" ", text)

        # 2. Single-line comments: # … or // …
        text = self._RE_SINGLELINE_COMMENT.sub(" ", text)

        # 3. String literals → generic token (double-quoted first,
        #    then single-quoted, to avoid partial matches)
        text = self._RE_DOUBLE_STRING.sub(self._STRING_TOKEN, text)
        text = self._RE_SINGLE_STRING.sub(self._STRING_TOKEN, text)

        # 4. Lowercase
        text = text.lower()

        # 5. Collapse whitespace
        text = self._RE_WHITESPACE.sub(" ", text).strip()

        return text

    # ── fit / transform ─────────────────────────────────────────

    def fit_transform(self, code_texts: List[str]) -> np.ndarray:
        """Preprocess, fit, and transform a list of code strings.

        This is the primary entry point.  After calling this method:
            * ``self.fitted`` is ``True``
            * ``self.corpus_texts`` holds the preprocessed strings
            * The returned matrix has shape ``(n_files, n_features)``

        Edge cases handled:
            * **Empty / comment-only files** — preprocessed to ``""``;
              the vectorizer produces a zero-vector for them (no
              spurious similarity).
            * **Very short files** (< 3 tokens after cleaning) — kept
              as-is; ``min_df=1`` ensures their tokens still appear in
              the vocabulary.

        Args:
            code_texts: Raw source-code strings, one per file.

        Returns:
            A dense ``numpy.ndarray`` of shape
            ``(len(code_texts), n_features)`` containing TF-IDF scores.

        Raises:
            ValueError: If ``code_texts`` is empty or contains fewer
                than 2 documents (pairwise comparison is meaningless
                with a single file).
        """
        if not code_texts:
            raise ValueError("code_texts must be a non-empty list.")
        if len(code_texts) < 2:
            raise ValueError(
                "At least 2 code texts are required for pairwise analysis."
            )

        # Preprocess every file
        self.corpus_texts = [self.preprocess_code(text) for text in code_texts]

        # Guard: if *all* documents are empty after preprocessing,
        # return a zero matrix rather than letting sklearn raise.
        if all(t == "" for t in self.corpus_texts):
            self.fitted = True
            return np.zeros((len(code_texts), 0), dtype=np.float64)

        # Fit + transform  →  sparse CSR matrix  →  dense ndarray
        tfidf_matrix = self.vectorizer.fit_transform(self.corpus_texts)
        self.fitted = True

        return tfidf_matrix.toarray()

    # ── feature inspection helpers ──────────────────────────────

    def get_feature_names(self) -> List[str]:
        """Return the vocabulary learnt during fitting.

        Returns:
            Sorted list of feature (token / bigram) strings.

        Raises:
            RuntimeError: If called before :meth:`fit_transform`.
        """
        if not self.fitted:
            raise RuntimeError(
                "Vectorizer has not been fitted yet. "
                "Call fit_transform() first."
            )
        return list(self.vectorizer.get_feature_names_out())

    def get_top_features(
        self, vector_index: int, top_n: int = 10
    ) -> List[Tuple[str, float]]:
        """Return the most distinctive tokens for a specific document.

        "Distinctive" = highest TF-IDF score in the file's vector.

        Args:
            vector_index: Zero-based index of the document in the
                corpus (i.e. the row index in the TF-IDF matrix).
            top_n: Number of top features to return (default ``10``).

        Returns:
            A list of ``(token, tfidf_score)`` tuples sorted by score
            in descending order.

        Raises:
            RuntimeError: If called before :meth:`fit_transform`.
            IndexError: If ``vector_index`` is out of range.
        """
        if not self.fitted:
            raise RuntimeError(
                "Vectorizer has not been fitted yet. "
                "Call fit_transform() first."
            )

        # Re-transform the stored corpus to get per-document vectors
        tfidf_matrix = self.vectorizer.transform(self.corpus_texts)

        if vector_index < 0 or vector_index >= tfidf_matrix.shape[0]:
            raise IndexError(
                f"vector_index {vector_index} is out of range for a "
                f"corpus of {tfidf_matrix.shape[0]} documents."
            )

        feature_names: List[str] = self.get_feature_names()
        vector = tfidf_matrix[vector_index].toarray().flatten()

        # Pair each feature with its score, sort descending
        scored = [(feature_names[i], float(vector[i])) for i in range(len(vector))]
        scored.sort(key=lambda pair: pair[1], reverse=True)

        return scored[:top_n]
