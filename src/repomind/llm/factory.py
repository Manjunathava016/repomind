import os

from repomind.llm.ollama import OllamaLLM
from repomind.llm.openai_compat import OpenAICompatLLM

DEFAULT_MODELS = {
    "ollama": "qwen2.5-coder:3b",
    "groq": "openai/gpt-oss-120b",
    }


def get_llm(provider: str = "ollama", model: str | None = None):
    model = model or DEFAULT_MODELS.get(provider)
    if provider == "ollama":
        return OllamaLLM(model=model)
    if provider == "groq":
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise SystemExit("GROQ_API_KEY is missing. Add it to your .env file.")
        return OpenAICompatLLM(model, "https://api.groq.com/openai/v1", key)
    raise SystemExit(f"Unknown provider: {provider}")