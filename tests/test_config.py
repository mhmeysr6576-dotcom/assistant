import pytest

from assistant.config import AppSettings


def test_settings_roundtrip(tmp_path) -> None:
    settings = AppSettings()
    path = tmp_path / "settings.json"
    settings.save(path)
    assert AppSettings.load(path) == settings


def test_load_missing_uses_defaults(tmp_path) -> None:
    assert AppSettings.load(tmp_path / "missing.json") == AppSettings()


def test_remote_server_rejected() -> None:
    settings = AppSettings(server_url="https://example.com")
    with pytest.raises(ValueError, match="loopback"):
        settings.validate()


def test_invalid_context_rejected() -> None:
    with pytest.raises(ValueError, match="context_size"):
        AppSettings(context_size=32).validate()
