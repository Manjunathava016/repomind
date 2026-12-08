import typer
from dotenv import load_dotenv

from repomind.ingest.chunker import chunk_files
from repomind.ingest.loader import load_files, summarize
from repomind.llm.factory import get_llm
from repomind.retrieval.index import build_index, get_searcher
from repomind.evaluation.retrieval import evaluate, load_questions, missing_gold_files

load_dotenv()

app = typer.Typer(help="RepoMind: an agentic codebase assistant.")


@app.callback()
def main():
    """RepoMind: an agentic codebase assistant."""


@app.command()
def chat(question: str, provider: str = "ollama", model: str = ""):
    """Ask an LLM a question (no retrieval yet)."""
    llm = get_llm(provider, model or None)
    print(llm.generate([{"role": "user", "content": question}]))


@app.command()
def scan(path: str):
    """List the readable files in a folder."""
    files = load_files(path)
    total_chars = sum(len(f["text"]) for f in files)
    print(f"Found {len(files)} files, {total_chars:,} characters")
    for ext, count in summarize(files).most_common():
        print(f"  {ext:6} {count}")


@app.command()
def chunk(path: str, size: int = 1000, overlap: int = 200):
    """Split a folder's files into chunks and show stats."""
    chunks = chunk_files(load_files(path), size, overlap)
    avg = sum(len(c["text"]) for c in chunks) // max(len(chunks), 1)
    print(f"{len(chunks)} chunks, average {avg} characters")
    sample = chunks[len(chunks) // 2]
    print(f"\nSample chunk from {sample['id']}:\n{'-' * 40}\n{sample['text']}")



@app.command()
def index(path: str, out: str = "data/index/default", with_path: bool = False):
    """Chunk and embed a folder, then save a searchable index."""
    chunks = chunk_files(load_files(path))
    print(f"Embedding {len(chunks)} chunks...")
    build_index(chunks, out, with_path)
    print(f"Saved index to {out}")


@app.command()
def search(
    query: str,
    index_dir: str = "data/index/default",
    k: int = 5,
    mode: str = "dense",
):
    """Find the chunks most relevant to a question."""
    fn = get_searcher(mode)
    for r in fn(query, index_dir, k):
        print(f"{r['score']:.3f}  {r['id']}")
        print("   " + r["text"][:150].replace("\n", " "))

@app.command(name="eval")
def eval_retrieval(
    dataset: str = "evals/datasets/flask.json",
    index_dir: str = "data/index/flask",
    k: int = 5,
    mode: str = "dense",
):
    """Score retrieval quality: recall@k and MRR."""
    questions = load_questions(dataset)
    missing = missing_gold_files(questions, index_dir)
    if missing:
        print("WARNING: these gold files are not in the index (fix the paths):")
        for p in sorted(missing):
            print(f"  {p}")
        print()
    rows, recall, mrr = evaluate(questions, index_dir, k, mode)
    for r in rows:
        rank = r["rank"] or "miss"
        print(f"  rank {rank!s:>4}  {r['question']}")
    print(f"\nRecall@{k}: {recall:.2f}   MRR: {mrr:.3f}")
    
if __name__ == "__main__":
    
    app()
    