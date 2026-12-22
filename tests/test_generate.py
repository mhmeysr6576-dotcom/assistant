import torch

from assistant.generate import generate
from assistant.model import ModelConfig, TinyTransformerLM
from assistant.tokenizer import CharacterTokenizer


def test_generate_extends_prompt() -> None:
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
    model = TinyTransformerLM(config).eval()
    result = generate(model, tokenizer, "ab", max_new_tokens=3, temperature=1.0)
    assert result.startswith("ab")
    assert len(result) == 5
