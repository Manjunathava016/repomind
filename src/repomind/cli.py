import typer
from dotenv import load_dotenv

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


if __name__ == "__main__":
    app()