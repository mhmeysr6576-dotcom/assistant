from __future__ import annotations


class CharacterTokenizer:
    def __init__(self, vocabulary: list[str] | None = None) -> None:
        self.vocabulary = vocabulary or []

    @classmethod
    def from_text(cls, text: str) -> CharacterTokenizer:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, tokens: list[int]) -> str:
        raise NotImplementedError

    def to_dict(self) -> dict[str, object]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CharacterTokenizer:
        raise NotImplementedError
