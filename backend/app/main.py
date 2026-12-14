import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.services.parser import extract_pages
from app.services.chunker import chunk_pages
from app.services.embedder import embed_documents
from app.services.rag_pipeline import answer_question

app = FastAPI(title="RAG Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # your React app later
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_MB = 10
STORE = {"chunks": [], "vecs": None, "filename": None}  # one document, in memory


class Question(BaseModel):
    question: str


@app.get("/")
def health():
    return {"status": "ok", "document": STORE["filename"]}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported for now.")

    data = file.file.read()
    if len(data) > MAX_MB * 1024 * 1024:
        raise HTTPException(400, f"File is larger than {MAX_MB} MB.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        pages = extract_pages(path)
    finally:
        os.remove(path)

    if not pages:
        raise HTTPException(400, "No readable text found. Scanned PDFs are not supported yet.")

    chunks = chunk_pages(pages)
    vecs = embed_documents([c["text"] for c in chunks])
    STORE.update(chunks=chunks, vecs=vecs, filename=file.filename)
    return {"filename": file.filename, "pages": len(pages), "chunks": len(chunks)}


@app.post("/ask")
def ask(body: Question):
    if STORE["vecs"] is None:
        raise HTTPException(400, "Upload a document first.")
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "Question is empty.")
    return answer_question(question, STORE["vecs"], STORE["chunks"])