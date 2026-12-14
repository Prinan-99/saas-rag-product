import numpy as np


def top_matches(question_vec, chunk_vecs, chunks, k: int = 4) -> list[dict]:
    """Return the k chunks most similar to the question, with scores."""
    scores = chunk_vecs @ question_vec
    best = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]