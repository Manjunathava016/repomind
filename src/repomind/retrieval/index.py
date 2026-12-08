import json
import re
from functools import lru_cache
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

def tokenize(text: str) -> list[str]:
    """Lowercase word pieces. Splits CamelCase so 'RequestBase' -> request, base."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=2)
def _bm25(index_dir: str):
    from rank_bm25 import BM25Okapi

    chunks = json.loads((Path(index_dir) / "chunks.json").read_text())
    return BM25Okapi([tokenize(c["path"] + " " + c["text"]) for c in chunks])


def hybrid_search(query: str, index_dir: str, k: int = 5, pool: int = 50, rrf_k: int = 60):
    """Merge embedding search and BM25 keyword search with Reciprocal Rank Fusion."""
    path = Path(index_dir)
    vectors = np.load(path / "vectors.npy")
    chunks = json.loads((path / "chunks.json").read_text())

    q = get_model().encode([query], normalize_embeddings=True)[0]
    dense_rank = np.argsort(-(vectors @ q))[:pool]
    bm25_rank = np.argsort(-_bm25(index_dir).get_scores(tokenize(query)))[:pool]

    fused: dict[int, float] = {}
    for ranking in (dense_rank, bm25_rank):
        for pos, i in enumerate(ranking):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + pos + 1)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    return [{**chunks[i], "score": fused[i]} for i in top]

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def rerank_search(query: str, index_dir: str, k: int = 5, candidates: int = 20):
    """Hybrid search for candidates, then re-score each (question, chunk) pair."""
    pool = hybrid_search(query, index_dir, k=candidates)
    pairs = [(query, c["path"] + "\n" + c["text"]) for c in pool]
    scores = get_reranker().predict(pairs)
    order = np.argsort(-scores)[:k]
    return [{**pool[i], "score": float(scores[i])} for i in order]


def get_searcher(mode: str):
    return {"dense": search_index, "hybrid": hybrid_search, "rerank": rerank_search}[mode]