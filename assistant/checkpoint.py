from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from .model import ModelConfig, TinyTransformerLM
from .tokenizer import CharacterTokenizer


def save_checkpoint(
    path: Path, model: TinyTransformerLM, tokenizer: CharacterTokenizer
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": asdict(model.config),
            "tokenizer": tokenizer.to_dict(),
            "model_state": model.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: Path, device: str = "cpu"
) -> tuple[TinyTransformerLM, CharacterTokenizer]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    tokenizer = CharacterTokenizer.from_dict(checkpoint["tokenizer"])
    model = TinyTransformerLM(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, tokenizer
