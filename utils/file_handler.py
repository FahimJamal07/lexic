"""
LCIA — File Handler
====================
Handles uploaded file reading, validation, and metadata extraction.
Supports multiple programming languages and graceful encoding fallback.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple

from streamlit.runtime.uploaded_file_manager import UploadedFile

from utils.constants import MAX_FILE_SIZE_MB, SUPPORTED_EXTENSIONS


# ──────────────────────────────────────────────
# Data Model
# ──────────────────────────────────────────────

@dataclass
class FileContent:
    """Represents a single uploaded source-code file."""

    filename: str
    content: str
    language: str
    size_bytes: int
    lines: int


# ──────────────────────────────────────────────
# Extension → Language Mapping
# ──────────────────────────────────────────────

_EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "Python",
    ".java": "Java",
    ".js": "JavaScript",
    ".ts": "TypeScript",
    ".cpp": "C++",
    ".c": "C",
    ".cs": "C#",
}


def _detect_language(filename: str) -> str:
    """Return the human-readable language name based on file extension.

    Args:
        filename: Name of the file (with extension).

    Returns:
        Language string, or ``"Unknown"`` if the extension is not mapped.
    """
    ext = os.path.splitext(filename)[1].lower()
    return _EXTENSION_LANGUAGE_MAP.get(ext, "Unknown")


# ──────────────────────────────────────────────
# Core Functions
# ──────────────────────────────────────────────

def read_uploaded_files(uploaded_files: List[UploadedFile]) -> List[FileContent]:
    """Read and decode a list of Streamlit uploaded files.

    Each file is decoded with UTF-8 first; if that fails, latin-1 is used
    as a fallback.  Binary files (those that fail both decodings) are
    silently skipped.

    Args:
        uploaded_files: List of ``UploadedFile`` objects from Streamlit's
            file uploader widget.

    Returns:
        A list of :class:`FileContent` objects for every successfully
        decoded file.
    """
    results: List[FileContent] = []

    for uploaded_file in uploaded_files:
        try:
            raw_bytes: bytes = uploaded_file.read()

            # Attempt UTF-8 first, then fall back to latin-1
            try:
                content = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    content = raw_bytes.decode("latin-1")
                except UnicodeDecodeError:
                    # Binary file — skip silently
                    continue

            # Quick binary-content heuristic: skip files with null bytes
            if "\x00" in content:
                continue

            filename: str = uploaded_file.name
            size_bytes: int = len(raw_bytes)
            line_count: int = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
            language: str = _detect_language(filename)

            results.append(
                FileContent(
                    filename=filename,
                    content=content,
                    language=language,
                    size_bytes=size_bytes,
                    lines=line_count,
                )
            )

        except Exception:
            # Catch-all: if anything unexpected happens, skip the file
            continue

    return results


def validate_files(files: List[UploadedFile]) -> Tuple[bool, str]:
    """Validate a list of uploaded files before processing.

    Checks performed:
        1. At least **2** files must be uploaded (pairwise comparison needs ≥ 2).
        2. Every file must have a supported extension.
        3. No single file may exceed :data:`MAX_FILE_SIZE_MB`.

    Args:
        files: List of ``UploadedFile`` objects from Streamlit.

    Returns:
        A tuple ``(is_valid, error_message)``.  When ``is_valid`` is
        ``True``, ``error_message`` is an empty string.
    """
    if len(files) < 2:
        return False, "Please upload at least 2 files for pairwise comparison."

    max_size_bytes: int = MAX_FILE_SIZE_MB * 1024 * 1024

    for f in files:
        # --- Extension check ---
        ext = os.path.splitext(f.name)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(SUPPORTED_EXTENSIONS)
            return (
                False,
                f"Unsupported file type '{ext}' for file '{f.name}'. "
                f"Supported extensions: {supported}",
            )

        # --- Size check ---
        if f.size > max_size_bytes:
            size_mb = f.size / (1024 * 1024)
            return (
                False,
                f"File '{f.name}' is {size_mb:.1f} MB, which exceeds the "
                f"{MAX_FILE_SIZE_MB} MB limit.",
            )

    return True, ""


def get_file_stats(file: FileContent) -> dict:
    """Extract summary statistics for a single :class:`FileContent` object.

    Args:
        file: A :class:`FileContent` instance.

    Returns:
        A dictionary with keys:
            - ``filename`` (str)
            - ``language`` (str)
            - ``lines`` (int)
            - ``size_kb`` (float, rounded to 2 decimals)
            - ``words`` (int)
    """
    return {
        "filename": file.filename,
        "language": file.language,
        "lines": file.lines,
        "size_kb": round(file.size_bytes / 1024, 2),
        "words": len(file.content.split()),
    }
