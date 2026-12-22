from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import AppSettings


class LocalModelClient:
    def __init__(self, settings: AppSettings, timeout: int = 300) -> None:
        self.settings = settings
        self.timeout = timeout

    def chat(self, message: str) -> str:
        self.settings.validate()
        url = self.settings.server_url.rstrip("/") + "/v1/chat/completions"
        payload = {
            "model": self.settings.model_path,
            "messages": [{"role": "user", "content": message}],
            "temperature": self.settings.temperature,
            "max_tokens": 256,
            "stream": False,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Local model connection failed: {error}") from error
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("Invalid response from local model") from error
