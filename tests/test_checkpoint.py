from pathlib import Path

import torch

from assistant.checkpoint import load_checkpoint, save_checkpoint
from assistant.model import ModelConfig, TinyTransformerLM
from assistant.tokenizer import CharacterTokenizer


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    tokenizer = CharacterTokenizer.from_text("abc")
    config = ModelConfig(
        vocab_size=len(tokenizer),
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        max_seq_len=8,
    )
    model = TinyTransformerLM(config)
    checkpoint_path = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint_path, model, tokenizer)
    loaded_model, loaded_tokenizer = load_checkpoint(checkpoint_path)
    assert loaded_tokenizer.vocabulary == tokenizer.vocabulary
    assert loaded_model.config == config
    for expected, actual in zip(model.parameters(), loaded_model.parameters()):
        assert torch.equal(expected, actual)
