import pytest

from assistant.tokenizer import CharacterTokenizer


def test_encode_decode_roundtrip() -> None:
    tokenizer = CharacterTokenizer.from_text("ababa")
    text = "abba"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_serialization_roundtrip() -> None:
    tokenizer = CharacterTokenizer.from_text("abc")
    restored = CharacterTokenizer.from_dict(tokenizer.to_dict())
    assert restored.vocabulary == tokenizer.vocabulary
    assert restored.encode("cab") == tokenizer.encode("cab")


def test_unknown_character_raises_error() -> None:
    tokenizer = CharacterTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="Unknown character"):
        tokenizer.encode("abcd")
