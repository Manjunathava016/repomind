import typer
from dotenv import load_dotenv

from repomind.ingest.loader import load_files, summarize
from repomind.llm.factory import get_llm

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


if __name__ == "__main__":
    app()