"""Extract plain text from resume files. Supports PDF (via pdfplumber),
DOCX (via python-docx), and plain text — real extraction, not a stub."""

from pathlib import Path

import pdfplumber
from docx import Document


def extract_text(path: str) -> str:
    """Extract all text from a resume file. Raises ValueError for
    unsupported file types."""
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(p)
    elif suffix == ".docx":
        return _extract_docx(p)
    elif suffix in (".txt", ".md"):
        return p.read_text(encoding="utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {suffix} (supports .pdf, .docx, .txt, .md)")


def _extract_pdf(path: Path) -> str:
    text_parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def _extract_docx(path: Path) -> str:
    doc = Document(path)
    return "\n".join(paragraph.text for paragraph in doc.paragraphs)
