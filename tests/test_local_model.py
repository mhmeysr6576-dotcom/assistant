import json
from unittest.mock import patch

from assistant.config import AppSettings
from assistant.local_model import LocalModelClient


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_chat_sends_request_and_parses_response() -> None:
    settings = AppSettings(assistant_type="Local LLM", model_path="model.gguf")
    client = LocalModelClient(settings)
    payload = {"choices": [{"message": {"content": "Merhaba!"}}]}
    with patch("assistant.local_model.urllib.request.urlopen") as urlopen:
        urlopen.return_value = FakeResponse(payload)
        result = client.chat("Merhaba")
    assert result == "Merhaba!"
    request = urlopen.call_args.args[0]
    assert request.full_url == "http://127.0.0.1:8080/v1/chat/completions"
    body = json.loads(request.data.decode("utf-8"))
    assert body["messages"] == [{"role": "user", "content": "Merhaba"}]
