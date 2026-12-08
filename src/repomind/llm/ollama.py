import httpx


class OllamaLLM:
    def __init__(
        self,
        model: str = "qwen2.5-coder:3b",
        host: str = "http://localhost:11434",
    ):
        self.model = model
        self.host = host

    def generate(self, messages, **kwargs) -> str:
        resp = httpx.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False},
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]