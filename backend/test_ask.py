import sys
from app.services.parser import extract_pages
from app.services.chunker import chunk_pages
from app.services.embedder import embed_documents
from app.services.rag_pipeline import answer_question

chunks = chunk_pages(extract_pages(sys.argv[1]))
print(f"Embedding {len(chunks)} chunks...")
vecs = embed_documents([c["text"] for c in chunks])
print("Ready. Type a question (or 'quit').\n")

while True:
    q = input("You: ").strip()
    if q.lower() in ("quit", "exit", ""):
        break
    r = answer_question(q, vecs, chunks)
    print(f"\nBot: {r['answer']}")
    print(f"Pages: {r['sources']} | top score: {r['top_score']:.3f}\n")