import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(override=True)
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")


def _embed(texts: list[str], task_type: str) -> np.ndarray:
    vectors = []
    for i in range(0, len(texts), 50):  # small batches
        batch = texts[i:i + 50]
        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    # normalize so a simple dot product equals cosine similarity
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def embed_documents(texts: list[str]) -> np.ndarray:
    return _embed(texts, "RETRIEVAL_DOCUMENT")


def embed_question(question: str) -> np.ndarray:
    return _embed([question], "RETRIEVAL_QUERY")[0]