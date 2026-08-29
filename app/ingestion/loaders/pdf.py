import logfire
from typing import Dict, List, Tuple
from pypdf import PdfReader


def parse_pdf(file_path: str) -> Tuple[str, List[Dict[str, any]]]:
    """
    Extract text from a PDF locally with page-by-page tracking.
    
    Returns:
        tuple (full_text, pages_list)
        where pages_list is a list of dicts:
        [{"page_number": 1, "text": "...", "char_count": 1200}, ...]
    """
    with logfire.span("PDF Parsing (local)", filename=file_path):
        try:
            reader = PdfReader(file_path)
            total_pages = len(reader.pages)
            logfire.info(f"PDF '{file_path}' has {total_pages} pages.")

            pages: List[Dict[str, any]] = []
            blank_pages: List[int] = []

            for i, page in enumerate(reader.pages):
                page_num = i + 1
                try:
                    text = page.extract_text() or ""
                except Exception as ex:
                    logfire.warning(f"pypdf extraction error on page {page_num}: {ex}")
                    text = ""

                if text.strip():
                    pages.append({
                        "page_number": page_num,
                        "text": text.strip(),
                        "char_count": len(text.strip()),
                    })
                else:
                    blank_pages.append(page_num)

            # Fallback: use pdfplumber for any pages pypdf returned blank
            if blank_pages:
                logfire.info(f"pypdf returned blank on pages {blank_pages} — retrying with pdfplumber.")
                try:
                    import pdfplumber
                    with pdfplumber.open(file_path) as pdf:
                        for page_num in blank_pages:
                            if page_num <= len(pdf.pages):
                                page = pdf.pages[page_num - 1]
                                fallback_text = page.extract_text() or ""
                                if fallback_text.strip():
                                    pages.append({
                                        "page_number": page_num,
                                        "text": fallback_text.strip(),
                                        "char_count": len(fallback_text.strip()),
                                    })
                except Exception as plumber_err:
                    logfire.warning(f"pdfplumber fallback failed: {plumber_err}")

            # Sort pages by page_number
            pages.sort(key=lambda p: p["page_number"])

            # Construct full combined text
            full_text = "\n\n".join([f"--- PAGE {p['page_number']} ---\n{p['text']}" for p in pages])

            if not full_text.strip():
                logfire.warning(f"No text extracted from {file_path}. File may be fully scanned/image-based.")
            else:
                logfire.info(f"Successfully extracted {len(pages)} valid pages ({len(full_text)} characters) from '{file_path}'.")

            return full_text, pages

        except Exception as e:
            logfire.error(f"PDF Parse Failed for {file_path}: {e}")
            raise
