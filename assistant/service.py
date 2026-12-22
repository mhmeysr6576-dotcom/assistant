from __future__ import annotations

from pathlib import Path

from .checkpoint import load_checkpoint
from .config import AppSettings
from .generate import generate
from .local_model import LocalModelClient
from .model import TinyTransformerLM
from .tokenizer import CharacterTokenizer


class AssistantService:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._tiny_model: TinyTransformerLM | None = None
        self._tiny_tokenizer: CharacterTokenizer | None = None
        self._tiny_model_path: str | None = None

    def ask(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        self.settings.validate()
        if self.settings.assistant_type == "Tiny Assistant":
            return self._ask_tiny(question)
        return LocalModelClient(self.settings).chat(question)

    def _ask_tiny(self, question: str) -> str:
        if (
            self._tiny_model is None
            or self._tiny_tokenizer is None
            or self._tiny_model_path != self.settings.model_path
        ):
            self._tiny_model, self._tiny_tokenizer = load_checkpoint(
                Path(self.settings.model_path)
            )
            self._tiny_model_path = self.settings.model_path
        prompt = f"Soru: {question}\nCevap: "
        text = generate(
            self._tiny_model,
            self._tiny_tokenizer,
            prompt,
            max_new_tokens=128,
            temperature=self.settings.temperature,
            stop_on_blank_line=True,
        )
        if text.startswith(prompt):
            return text[len(prompt) :].strip()
        return text.strip()
