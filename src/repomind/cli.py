import typer

from repomind.llm.ollama import OllamaLLM

app = typer.Typer(help="RepoMind: an agentic codebase assistant.")


@app.callback()
def main():
    """RepoMind: an agentic codebase assistant."""


@app.command()
def chat(question: str, model: str = "qwen2.5-coder:3b"):
    """Ask the LLM a question (no retrieval yet)."""
    llm = OllamaLLM(model=model)
    print(llm.generate([{"role": "user", "content": question}]))


if __name__ == "__main__":
    app()