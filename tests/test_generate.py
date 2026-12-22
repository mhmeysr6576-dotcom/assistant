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


def test_generate_stops_on_blank_line() -> None:
    class NewlineModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = ModelConfig(vocab_size=3, max_seq_len=8)
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            logits = torch.full(
                (input_ids.size(0), input_ids.size(1), 3), -10.0
            )
            logits[:, :, 0] = 10.0
            return logits

    tokenizer = CharacterTokenizer(["\n", "a", "b"])
    result = generate(
        NewlineModel(),
        tokenizer,
        "a",
        max_new_tokens=5,
        temperature=1.0,
        stop_on_blank_line=True,
    )
    assert result == "a\n\n"
