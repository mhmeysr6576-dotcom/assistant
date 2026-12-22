import torch

from assistant.data import create_sequences
from assistant.model import ModelConfig, TinyTransformerLM
from assistant.train import train_model


def test_training_reduces_loss_on_tiny_dataset() -> None:
    torch.manual_seed(0)
    inputs, targets = create_sequences([0, 1, 2, 3] * 8, sequence_length=3)
    config = ModelConfig(
        vocab_size=4,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        max_seq_len=3,
    )
    model = TinyTransformerLM(config)
    losses = train_model(
        model,
        inputs,
        targets,
        epochs=30,
        batch_size=4,
        learning_rate=0.01,
    )
    assert len(losses) == 30
    assert losses[-1] < losses[0]
