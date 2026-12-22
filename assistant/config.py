from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass
class AppSettings:
    assistant_type: str = "Tiny Assistant"
    model_path: str = "models/tiny-assistant.pt"
    server_url: str = "http://127.0.0.1:8080"
    context_size: int = 512
    threads: int = 2
    temperature: float = 0.7
    allow_file_read: bool = False
    allow_file_write: bool = False
    allow_system_commands: bool = False

    def validate(self) -> None:
        if self.assistant_type not in {"Tiny Assistant", "Local LLM"}:
            raise ValueError("Unsupported assistant type")
        if not self.model_path.strip():
            raise ValueError("Model path must not be empty")
        parsed = urlparse(self.server_url)
        if parsed.scheme != "http" or parsed.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError("Server URL must use loopback HTTP")
        if not 128 <= self.context_size <= 2048:
            raise ValueError("context_size must be between 128 and 2048")
        if not 1 <= self.threads <= 8:
            raise ValueError("threads must be between 1 and 8")
        if not 0.1 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.1 and 2.0")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> AppSettings:
        settings = cls(**data)
        settings.validate()
        return settings

    def save(self, path: Path) -> None:
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> AppSettings:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid settings file")
        return cls.from_dict(data)
