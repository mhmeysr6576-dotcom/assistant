from unittest.mock import Mock, patch

from assistant.config import AppSettings
from assistant.service import AssistantService


@patch("assistant.service.generate")
@patch("assistant.service.load_checkpoint")
def test_tiny_service_returns_answer(load_checkpoint, generate) -> None:
    load_checkpoint.return_value = (Mock(), Mock())
    generate.return_value = "Soru: Merhaba\nCevap: Merhaba!"
    settings = AppSettings(model_path="model.pt")
    service = AssistantService(settings)
    assert service.ask("Merhaba") == "Merhaba!"


@patch("assistant.service.LocalModelClient.chat")
def test_local_service_uses_client(chat) -> None:
    chat.return_value = "Yanıt"
    settings = AppSettings(assistant_type="Local LLM", model_path="model.gguf")
    assert AssistantService(settings).ask("Merhaba") == "Yanıt"
