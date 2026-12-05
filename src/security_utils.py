"""Small, testable security and validation helpers for Phase 8."""
from __future__ import annotations

import re
from pathlib import Path

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
ALLOWED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xls", ".csv", ".txt",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp",
}


def safe_filename(filename: str) -> str:
    """Return a basename without path traversal or control characters."""
    name = Path(str(filename or "")).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    name = name.replace("/", "_").replace("\\", "_").strip(" .")
    if not name or name in {".", ".."}:
        raise ValueError("Please provide a valid filename.")
    return name[:180]


def validate_upload(filename: str, size_bytes: int) -> str:
    """Validate the file extension and size; return its safe filename."""
    clean_name = safe_filename(filename)
    if Path(clean_name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("This file type is not supported.")
    if size_bytes <= 0:
        raise ValueError("The uploaded file is empty.")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise ValueError("File is too large. The maximum upload size is 50 MB.")
    return clean_name


def is_within_directory(candidate: str | Path, directory: str | Path) -> bool:
    """Check that a resolved path remains inside its intended directory."""
    try:
        Path(candidate).resolve().relative_to(Path(directory).resolve())
        return True
    except (ValueError, OSError):
        return False
