"""
CV Text Extraction — يدعم PDF, DOCX, TXT
"""
from pathlib import Path
import pdfplumber
from docx import Document
from langdetect import detect
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def extract_text(file_path: str) -> dict:
    """
    استخرج النص من CV بغض النظر عن الصيغة.

    Args:
        file_path: مسار الملف (PDF, DOCX, TXT)

    Returns:
        dict يحتوي على النص واللغة والمسار
    """
    path = Path(file_path)
    text = ""

    try:
        if path.suffix.lower() == ".pdf":
            text = _extract_from_pdf(path)
        elif path.suffix.lower() == ".docx":
            text = _extract_from_docx(path)
        elif path.suffix.lower() == ".txt":
            text = path.read_text(encoding="utf-8")
        else:
            logger.warning(f"Unsupported format: {path.suffix}")

    except Exception as e:
        logger.error(f"Failed to extract {file_path}: {e}")

    language = _detect_language(text)

    return {
        "file_name": path.name,
        "file_path": str(path),
        "text": text,
        "language": language,
        "char_count": len(text),
    }


def _extract_from_pdf(path: Path) -> str:
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()


def _extract_from_docx(path: Path) -> str:
    doc = Document(path)
    return "\n".join([para.text for para in doc.paragraphs if para.text])


def _detect_language(text: str) -> str:
    try:
        if len(text) < 20:
            return "unknown"
        return detect(text)
    except Exception:
        return "unknown"


def load_all_cvs(folder_path: str) -> list[dict]:
    """
    حمّل كل CVs من مجلد.
    """
    folder = Path(folder_path)
    supported = {".pdf", ".docx", ".txt"}
    files = [f for f in folder.iterdir() if f.suffix.lower() in supported]

    results = []
    for f in files:
        result = extract_text(str(f))
        if result["text"]:
            results.append(result)
            print(f"✅ {result['file_name']} ({result['language']}) — {result['char_count']} chars")
        else:
            print(f"❌ {f.name} — failed to extract")

    return results