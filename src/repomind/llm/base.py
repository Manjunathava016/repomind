from typing import Protocol

Message = dict[str, str]  # e.g. {"role": "user", "content": "hello"}


class LLM(Protocol):
    def generate(self, messages: list[Message], **kwargs) -> str: ...