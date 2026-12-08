import json
from pathlib import Path

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def get_model():
    """Load the embedding model once (imported here so other commands stay fast)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME)
    return _model


def build_index(chunks: list[dict], out_dir: str, with_path: bool = False) -> None:
    """Embed every chunk and save vectors + chunk info to disk."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    texts = [
        (f"File: {c['path']}\n{c['text']}" if with_path else c["text"])
        for c in chunks
    ]
    vectors = get_model().encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )
    np.save(out / "vectors.npy", vectors)
    (out / "chunks.json").write_text(json.dumps(chunks))


def search_index(query: str, index_dir: str, k: int = 5) -> list[dict]:
    """Return the k chunks most similar to the query."""
    path = Path(index_dir)
    vectors = np.load(path / "vectors.npy")
    chunks = json.loads((path / "chunks.json").read_text())
    q = get_model().encode([query], normalize_embeddings=True)[0]
    scores = vectors @ q  # vectors are normalized, so this is cosine similarity
    top = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in top]