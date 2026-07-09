"""
PDF text extraction utilities.

Keeping this in its own module makes it trivial to swap the extraction
backend later (e.g. add OCR support for scanned resumes with pytesseract)
without touching the API layer.
"""

import io
from pypdf import PdfReader


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extract plain text from a PDF file given as raw bytes.

    Raises:
        ValueError: if the PDF cannot be parsed at all.
    """
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise ValueError(f"Not a valid/parseable PDF: {exc}") from exc

    if reader.is_encrypted:
        # Try an empty-password unlock; many "protected" resume exports
        # are just owner-password locked with no user password.
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("PDF is password-protected and could not be opened") from exc

    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            text_parts.append(page_text)

    full_text = "\n".join(text_parts).strip()
    return full_text
