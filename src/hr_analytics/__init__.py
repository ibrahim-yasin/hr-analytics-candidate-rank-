"""
CV Text Extraction
Supports: PDF, DOCX, TXT

This module extracts clean text from CV files and detects language safely.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pdfplumber
from docx import Document
from langdetect import detect, detect_langs, LangDetectException


logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def extract_text(file_path: str | Path) -> dict[str, Any]:
    """
    Extract text from a CV file.

    Args:
        file_path: Path to a PDF, DOCX, or TXT file.

    Returns:
        Dictionary containing file metadata, extracted text, language, and status.
    """
    path = Path(file_path)

    result: dict[str, Any] = {
        "file_name": path.name,
        "file_path": str(path),
        "extension": path.suffix.lower(),
        "text": "",
        "language": "unknown",
        "char_count": 0,
        "success": False,
        "error": None,
    }

    if not path.exists():
        result["error"] = "File does not exist."
        logger.error("File does not exist: %s", path)
        return result

    if not path.is_file():
        result["error"] = "Path is not a file."
        logger.error("Path is not a file: %s", path)
        return result

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        result["error"] = f"Unsupported file format: {extension}"
        logger.warning("Unsupported file format: %s", path)
        return result

    try:
        if extension == ".pdf":
            text = _extract_from_pdf(path)
        elif extension == ".docx":
            text = _extract_from_docx(path)
        elif extension == ".txt":
            text = _extract_from_txt(path)
        else:
            text = ""

        text = _clean_text(text)

        result["text"] = text
        result["language"] = _detect_language(text)
        result["char_count"] = len(text)
        result["success"] = bool(text.strip())

        if not result["success"]:
            result["error"] = "No readable text extracted."

    except Exception as exc:
        result["error"] = str(exc)
        logger.exception("Failed to extract text from %s", path)

    return result


def _extract_from_pdf(path: Path) -> str:
    """
    Extract text from PDF using pdfplumber.

    Note:
        This works for text-based PDFs.
        Scanned image PDFs may return empty text unless OCR is added.
    """
    extracted_pages: list[str] = []

    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            try:
                page_text = page.extract_text(x_tolerance=1, y_tolerance=3)
                if page_text:
                    extracted_pages.append(page_text)
            except Exception as exc:
                logger.warning(
                    "Failed to extract page %s from %s: %s",
                    page_number,
                    path.name,
                    exc,
                )

    return "\n\n".join(extracted_pages)


def _extract_from_docx(path: Path) -> str:
    """
    Extract text from DOCX paragraphs and tables.
    """
    document = Document(path)
    parts: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            row_values = []
            for cell in row.cells:
                cell_text = _clean_text(cell.text)
                if cell_text:
                    row_values.append(cell_text)
            if row_values:
                parts.append(" | ".join(row_values))

    return "\n".join(parts)


def _extract_from_txt(path: Path) -> str:
    """
    Extract text from TXT file with encoding fallback.
    """
    encodings = ["utf-8", "utf-8-sig", "cp1256", "latin-1"]

    for encoding in encodings:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue

    return path.read_text(errors="ignore")


def _detect_language(text: str) -> str:
    """
    Detect language safely.

    Returns:
        Language code like 'en', 'ar', or 'unknown'.
    """
    cleaned = _clean_text(text)

    if len(cleaned) < 30:
        return "unknown"

    try:
        probabilities = detect_langs(cleaned)
        if probabilities and probabilities[0].prob >= 0.70:
            return probabilities[0].lang

        return detect(cleaned)

    except LangDetectException:
        return "unknown"
    except Exception:
        logger.exception("Language detection failed.")
        return "unknown"


def _clean_text(text: str) -> str:
    """
    Normalize extracted CV text.
    """
    if not text:
        return ""

    lines = []
    for line in text.replace("\r", "\n").split("\n"):
        line = " ".join(line.split())
        if line:
            lines.append(line)

    return "\n".join(lines).strip()


def load_all_cvs(
    folder_path: str | Path,
    recursive: bool = False,
    print_summary: bool = True,
) -> list[dict[str, Any]]:
    """
    Load and extract all supported CV files from a folder.

    Args:
        folder_path: Folder containing CV files.
        recursive: If True, search inside subfolders.
        print_summary: If True, print extraction summary.

    Returns:
        List of extracted CV dictionaries.
    """
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")

    if not folder.is_dir():
        raise NotADirectoryError(f"Path is not a folder: {folder}")

    pattern = "**/*" if recursive else "*"

    files = sorted(
        file
        for file in folder.glob(pattern)
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
        and not file.name.startswith("~$")
        and not file.name.startswith(".")
    )

    results: list[dict[str, Any]] = []

    for file in files:
        result = extract_text(file)

        if result["success"]:
            results.append(result)
            if print_summary:
                print(
                    f"✅ {result['file_name']} "
                    f"({result['language']}) — {result['char_count']} chars"
                )
        else:
            if print_summary:
                print(f"❌ {file.name} — {result['error']}")

    return results