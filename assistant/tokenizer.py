from __future__ import annotations


class CharacterTokenizer:
    def __init__(self, vocabulary: list[str]) -> None:
        if not vocabulary:
            raise ValueError("Vocabulary must not be empty")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary must not contain duplicates")
        if not all(isinstance(token, str) and len(token) == 1 for token in vocabulary):
            raise ValueError("Each vocabulary item must be a single character")
        self.vocabulary = list(vocabulary)
        self.token_to_id = {token: index for index, token in enumerate(self.vocabulary)}

    @classmethod
    def from_text(cls, text: str) -> CharacterTokenizer:
        if not text:
            raise ValueError("Text must not be empty")
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        tokens = []
        for character in text:
            if character not in self.token_to_id:
                raise ValueError(f"Unknown character: {character!r}")
            tokens.append(self.token_to_id[character])
        return tokens

    def decode(self, tokens: list[int]) -> str:
        characters = []
        for token in tokens:
            if not isinstance(token, int) or not 0 <= token < len(self.vocabulary):
                raise ValueError(f"Unknown token id: {token!r}")
            characters.append(self.vocabulary[token])
        return "".join(characters)

    def to_dict(self) -> dict[str, object]:
        return {"vocabulary": self.vocabulary}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CharacterTokenizer:
        vocabulary = data.get("vocabulary")
        if not isinstance(vocabulary, list) or not all(
            isinstance(token, str) for token in vocabulary
        ):
            raise ValueError("Invalid vocabulary")
        return cls(vocabulary)

    def __len__(self) -> int:
        return len(self.vocabulary)
