def chunk_text(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    """Split text into pieces of about `size` characters.
    Each piece overlaps the previous one so sentences are not cut off."""
    text = " ".join(text.split())  # clean extra spaces and line breaks
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # try to end at a sentence or space instead of mid-word
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - overlap
        nxt = text.find(" ", start)
        if nxt != -1 and nxt < end:
            start = nxt + 1  # begin at a whole word
    return chunks


def chunk_pages(pages: list[dict], size: int = 700, overlap: int = 100) -> list[dict]:
    """Chunk every page and remember which page each chunk came from."""
    result = []
    for p in pages:
        for piece in chunk_text(p["text"], size, overlap):
            result.append({"page": p["page"], "text": piece})
    return result