import sys
from app.services.parser import extract_pages
from app.services.chunker import chunk_pages
from app.services.embedder import embed_documents, embed_question
from app.services.retriever import top_matches

pdf = sys.argv[1]
question = " ".join(sys.argv[2:])

chunks = chunk_pages(extract_pages(pdf))
print(f"Embedding {len(chunks)} chunks...")
chunk_vecs = embed_documents([c["text"] for c in chunks])

q_vec = embed_question(question)
for m in top_matches(q_vec, chunk_vecs, chunks, k=3):
    print(f"\n--- Page {m['page']} | score {m['score']:.3f} ---")
    print(m["text"])