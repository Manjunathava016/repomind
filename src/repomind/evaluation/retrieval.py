import json
from pathlib import Path

from repomind.retrieval.index import hybrid_search, search_index


def load_questions(path: str) -> list[dict]:
    return json.loads(Path(path).read_text())


def missing_gold_files(questions: list[dict], index_dir: str) -> set[str]:
    """Gold file paths that don't exist in the index (likely typos)."""
    chunks = json.loads((Path(index_dir) / "chunks.json").read_text())
    known = {c["path"] for c in chunks}
    wanted = {p for q in questions for p in q["relevant_files"]}
    return wanted - known


def evaluate(questions: list[dict], index_dir: str, k: int = 5, mode: str = "dense"):
    search = hybrid_search if mode == "hybrid" else search_index
    rows = []
    for q in questions:
        results = search(q["question"], index_dir, k)
        relevant = set(q["relevant_files"])
        rank = next(
            (i + 1 for i, r in enumerate(results) if r["path"] in relevant), None
        )
        rows.append({"question": q["question"], "rank": rank})
    hits = [r for r in rows if r["rank"]]
    recall = len(hits) / len(rows)
    mrr = sum(1 / r["rank"] for r in hits) / len(rows)
    return rows, recall, mrr