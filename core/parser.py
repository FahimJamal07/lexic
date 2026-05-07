"""
LCIA — Code Parser
====================
Language detection, structural analysis, and identifier extraction
for uploaded source-code files.

This module provides heuristic-based language detection (extension +
keyword scanning), lightweight structural metrics (function / class /
import counts), and identifier tokenization for deeper analysis.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set


# ──────────────────────────────────────────────
# Extension → Language mapping
# ──────────────────────────────────────────────

_EXTENSION_MAP: Dict[str, str] = {
    ".py": "Python",
    ".java": "Java",
    ".js": "JavaScript",
    ".ts": "TypeScript",
    ".cpp": "C++",
    ".c": "C++",
    ".cs": "C#",
}

# ──────────────────────────────────────────────
# Keyword signatures per language (for fallback detection)
# ──────────────────────────────────────────────

_KEYWORD_SIGNATURES: Dict[str, List[str]] = {
    "Python": ["def ", "import ", "elif ", "print("],
    "Java": ["public class", "System.out", "void ", "@Override"],
    "JavaScript": ["const ", "let ", "function ", "=>"],
    "TypeScript": ["const ", "let ", "interface ", ": string", ": number"],
    "C++": ["#include", "cout", "cin", "std::"],
    "C#": ["using System", "namespace ", "Console.Write", "static void Main"],
}

# ──────────────────────────────────────────────
# Common keywords to exclude from identifier lists
# ──────────────────────────────────────────────

_LANGUAGE_KEYWORDS: Set[str] = {
    # Python
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else",
    "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
    "return", "try", "while", "with", "yield",
    # Java / C# / JS / TS common
    "abstract", "boolean", "byte", "case", "catch", "char", "const",
    "default", "do", "double", "enum", "export", "extends", "final",
    "float", "function", "goto", "implements", "instanceof", "int",
    "interface", "let", "long", "native", "new", "null", "package",
    "private", "protected", "public", "short", "static", "super",
    "switch", "synchronized", "this", "throw", "throws", "transient",
    "typeof", "undefined", "var", "void", "volatile",
    # C / C++
    "auto", "extern", "inline", "register", "signed", "sizeof",
    "struct", "template", "typedef", "union", "unsigned", "virtual",
    "include", "define", "ifdef", "ifndef", "endif", "pragma",
    "namespace", "using", "cout", "cin", "endl", "std",
    "string", "vector", "map", "set", "list",
}


# ──────────────────────────────────────────────
# Regex patterns (compiled once)
# ──────────────────────────────────────────────

_RE_IDENTIFIER = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")

# Function / method patterns
_RE_FUNC_PYTHON = re.compile(r"^\s*def\s+\w+", re.MULTILINE)
_RE_FUNC_JS = re.compile(r"\bfunction\s+\w+", re.MULTILINE)
_RE_FUNC_CLIKE = re.compile(
    r"(?:public|private|protected|static|void|int|float|double|string|bool"
    r"|char|long|short|var|let|const|async)\s+\w+\s*\(",
    re.MULTILINE,
)
_RE_ARROW_FUNC = re.compile(r"\b\w+\s*=\s*\(.*?\)\s*=>", re.MULTILINE)

# Class patterns
_RE_CLASS = re.compile(r"^\s*class\s+\w+", re.MULTILINE)

# Import patterns
_RE_IMPORT = re.compile(
    r"^\s*(?:import\s|from\s|#include\s|using\s|require\()", re.MULTILINE
)

# Comment patterns
_RE_COMMENT_LINE = re.compile(r"^\s*(?:#|//)", re.MULTILINE)

# Blank line
_RE_BLANK_LINE = re.compile(r"^\s*$", re.MULTILINE)


class CodeParser:
    """Language detection, structural metrics, and identifier extraction."""

    # ── language detection ──────────────────────────────────────

    @staticmethod
    def detect_language(filename: str, code: str) -> str:
        """Detect the programming language of a source file.

        Detection strategy (ordered by reliability):
            1. **Extension-based** — fast and accurate when the file
               has a recognised extension.
            2. **Keyword-based fallback** — scans the first portion of
               code for language-specific signatures and picks the
               language with the most matches.

        Args:
            filename: Name of the file (with extension).
            code:     Raw source-code string.

        Returns:
            Human-readable language name (e.g. ``"Python"``), or
            ``"Unknown"`` if detection fails.
        """
        # --- Strategy 1: file extension -----------------------------
        ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext in _EXTENSION_MAP:
            return _EXTENSION_MAP[ext]

        # --- Strategy 2: keyword scanning ---------------------------
        if not code or not code.strip():
            return "Unknown"

        best_lang = "Unknown"
        best_hits = 0

        for lang, keywords in _KEYWORD_SIGNATURES.items():
            hits = sum(1 for kw in keywords if kw in code)
            if hits > best_hits:
                best_hits = hits
                best_lang = lang

        return best_lang if best_hits > 0 else "Unknown"

    # ── structural analysis ─────────────────────────────────────

    @staticmethod
    def extract_structure(code: str, language: str) -> Dict[str, int]:
        """Extract structural metrics from source code.

        Counts various code constructs to give a high-level "shape"
        of the file.

        Args:
            code:     Raw source-code string.
            language: Language name (used to refine patterns, but
                      the method works reasonably for any language).

        Returns:
            A dictionary with the following integer keys:

            ============== ==========================================
            Key            Description
            ============== ==========================================
            functions      Number of function / method definitions
            classes        Number of class definitions
            imports        Number of import / include statements
            comments       Number of comment lines (``#`` or ``//``)
            blank_lines    Number of blank / whitespace-only lines
            code_lines     Total lines minus blank and comment lines
            total_lines    Total line count
            ============== ==========================================
        """
        if not code or not code.strip():
            return {
                "functions": 0,
                "classes": 0,
                "imports": 0,
                "comments": 0,
                "blank_lines": 0,
                "code_lines": 0,
                "total_lines": 0,
            }

        total_lines = code.count("\n") + (1 if not code.endswith("\n") else 0)

        # Functions / methods
        func_count = len(_RE_FUNC_PYTHON.findall(code))
        func_count += len(_RE_FUNC_JS.findall(code))
        func_count += len(_RE_FUNC_CLIKE.findall(code))
        func_count += len(_RE_ARROW_FUNC.findall(code))

        # De-duplicate: Python `def` also matches the C-like pattern
        # for `def`, so cap conservatively with a language hint.
        if language == "Python":
            func_count = len(_RE_FUNC_PYTHON.findall(code))

        class_count = len(_RE_CLASS.findall(code))
        import_count = len(_RE_IMPORT.findall(code))
        comment_count = len(_RE_COMMENT_LINE.findall(code))
        blank_count = len(_RE_BLANK_LINE.findall(code))

        code_lines = max(total_lines - blank_count - comment_count, 0)

        return {
            "functions": func_count,
            "classes": class_count,
            "imports": import_count,
            "comments": comment_count,
            "blank_lines": blank_count,
            "code_lines": code_lines,
            "total_lines": total_lines,
        }

    # ── identifier tokenization ─────────────────────────────────

    @staticmethod
    def tokenize_identifiers(code: str) -> List[str]:
        """Extract unique, non-keyword identifiers from source code.

        An *identifier* is any token matching ``[a-zA-Z_][a-zA-Z0-9_]*``.
        Common language keywords (Python, Java, JS, C++, C#) are
        filtered out so the result focuses on user-defined names.

        Args:
            code: Raw source-code string.

        Returns:
            A **sorted** list of unique identifier strings.  Returns an
            empty list for empty / whitespace-only input.
        """
        if not code or not code.strip():
            return []

        raw_tokens: List[str] = _RE_IDENTIFIER.findall(code)

        # Filter keywords (case-sensitive) and single characters
        unique: Set[str] = {
            tok
            for tok in raw_tokens
            if tok not in _LANGUAGE_KEYWORDS
            and tok.lower() not in _LANGUAGE_KEYWORDS
            and len(tok) > 1
        }

        return sorted(unique)
