import torch

from assistant.model import ModelConfig, TinyTransformerLM


def test_forward_shape_and_causality() -> None:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=11,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        max_seq_len=8,
    )
    model = TinyTransformerLM(config).eval()
    input_ids = torch.randint(0, 11, (2, 5))
    changed = input_ids.clone()
    changed[:, 3:] = torch.randint(0, 11, (2, 2))
    with torch.no_grad():
        logits = model(input_ids)
        changed_logits = model(changed)
    assert logits.shape == (2, 5, 11)
    assert torch.allclose(logits[:, :3], changed_logits[:, :3], atol=1e-5)
