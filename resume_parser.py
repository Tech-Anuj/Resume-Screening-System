"""
resume_parser.py
----------------
Extracts raw text content from resume files (PDF) using PyMuPDF (fitz).

This module is intentionally kept separate from NLP preprocessing so that
parsing (I/O + format handling) and text cleaning (NLP) remain independently
testable and swappable — e.g. you could add a .docx parser later without
touching any ranking logic.
"""

import os
import fitz  # PyMuPDF
import logging

logger = logging.getLogger(__name__)


class ResumeParser:
    """Handles extraction of text from resume files (currently PDF)."""

    SUPPORTED_EXTENSIONS = {".pdf"}

    def is_supported(self, filename: str) -> bool:
        ext = os.path.splitext(filename)[1].lower()
        return ext in self.SUPPORTED_EXTENSIONS

    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract all text from a PDF file using PyMuPDF.

        Args:
            file_path: absolute or relative path to the PDF file.

        Returns:
            A single string containing all extracted text, with page breaks
            represented as newlines.
        """
        text_chunks = []
        try:
            with fitz.open(file_path) as doc:
                for page_num, page in enumerate(doc):
                    page_text = page.get_text("text")
                    if page_text:
                        text_chunks.append(page_text)
        except Exception as e:
            logger.error(f"Failed to parse {file_path}: {e}")
            raise ValueError(f"Could not parse PDF '{os.path.basename(file_path)}': {e}")

        full_text = "\n".join(text_chunks).strip()

        if not full_text:
            raise ValueError(
                f"No extractable text found in '{os.path.basename(file_path)}'. "
                "The file may be a scanned image without OCR."
            )

        return full_text

    def extract_metadata(self, file_path: str) -> dict:
        """Extracts basic metadata (page count, file size) — useful for the UI."""
        with fitz.open(file_path) as doc:
            page_count = doc.page_count
        file_size_kb = round(os.path.getsize(file_path) / 1024, 1)
        return {"page_count": page_count, "file_size_kb": file_size_kb}

    def parse(self, file_path: str) -> dict:
        """
        Convenience wrapper: extracts text + metadata for a single resume file.
        """
        filename = os.path.basename(file_path)
        if not self.is_supported(filename):
            raise ValueError(f"Unsupported file type for '{filename}'. Only PDF is supported.")

        text = self.extract_text_from_pdf(file_path)
        metadata = self.extract_metadata(file_path)

        return {
            "filename": filename,
            "text": text,
            "metadata": metadata,
        }
