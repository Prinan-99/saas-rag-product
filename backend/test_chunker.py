import sys
from app.services.parser import extract_pages
from app.services.chunker import chunk_pages

path = sys.argv[1]
pages = extract_pages(path)
chunks = chunk_pages(pages)

print(f"Pages with text: {len(pages)}")
print(f"Total chunks: {len(chunks)}\n")
for c in chunks[:3]:
    print(f"--- Page {c['page']} ({len(c['text'])} characters) ---")
    print(c["text"], "\n")
