import pymupdf


def extract_pages(pdf_path: str) -> list[dict]:
    """Read a PDF and return one entry per page: {"page": 1, "text": "..."}"""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:  # skip empty pages
                pages.append({"page": i, "text": text})
    return pages
