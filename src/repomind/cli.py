import typer
from dotenv import load_dotenv

from repomind.ingest.chunker import chunk_files
from repomind.ingest.loader import load_files, summarize
from repomind.llm.factory import get_llm
from repomind.retrieval.index import build_index, search_index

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
def index(path: str, out: str = "data/index/default"):
    """Chunk and embed a folder, then save a searchable index."""
    chunks = chunk_files(load_files(path))
    print(f"Embedding {len(chunks)} chunks...")
    build_index(chunks, out)
    print(f"Saved index to {out}")


@app.command()
def search(query: str, index_dir: str = "data/index/default", k: int = 5):
    """Find the chunks most relevant to a question."""
    for r in search_index(query, index_dir, k):
        print(f"{r['score']:.3f}  {r['id']}")
        print("   " + r["text"][:150].replace("\n", " "))


if __name__ == "__main__":
    app()