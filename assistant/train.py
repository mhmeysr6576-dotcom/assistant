from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .checkpoint import save_checkpoint
from .data import create_sequences
from .model import ModelConfig, TinyTransformerLM
from .tokenizer import CharacterTokenizer


def train_model(
    model: TinyTransformerLM,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str = "cpu",
) -> list[float]:
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    if inputs.ndim != 2 or inputs.shape != targets.shape:
        raise ValueError("inputs and targets must have the same two-dimensional shape")
    if inputs.size(0) == 0:
        raise ValueError("Training data must not be empty")
    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, inputs.size(0)),
        shuffle=True,
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    losses = []
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_inputs, batch_targets in loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            logits = model(batch_inputs)
            loss = loss_function(
                logits.reshape(-1, logits.size(-1)),
                batch_targets.reshape(-1),
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * batch_inputs.size(0)
        losses.append(total_loss / inputs.size(0))
    return losses


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a character-level Transformer from a local text file"
    )
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(".checkpoints"))
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.sequence_length > args.max_seq_len:
        parser.error("--sequence-length cannot exceed --max-seq-len")
    text = args.text_file.read_text(encoding="utf-8")
    if not text:
        parser.error("Text file must not be empty")
    torch.manual_seed(args.seed)
    tokenizer = CharacterTokenizer.from_text(text)
    tokens = tokenizer.encode(text)
    try:
        inputs, targets = create_sequences(
            tokens, args.sequence_length, stride=args.stride
        )
    except ValueError as error:
        parser.error(str(error))
    config = ModelConfig(
        vocab_size=len(tokenizer),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
    )
    model = TinyTransformerLM(config)
    losses = train_model(
        model,
        inputs,
        targets,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
    )
    for epoch, loss in enumerate(losses, start=1):
        print(f"epoch {epoch}/{args.epochs} loss={loss:.4f}")
    checkpoint_path = args.output_dir / "checkpoint.pt"
    save_checkpoint(checkpoint_path, model, tokenizer)
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
