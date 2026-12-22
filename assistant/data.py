from __future__ import annotations

import torch


def create_sequences(
    tokens: list[int], sequence_length: int, stride: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if stride is None:
        stride = sequence_length
    if stride <= 0:
        raise ValueError("stride must be positive")
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    for start in range(0, len(tokens) - sequence_length, stride):
        chunk = tokens[start : start + sequence_length + 1]
        if len(chunk) != sequence_length + 1:
            break
        inputs.append(chunk[:-1])
        targets.append(chunk[1:])
    if not inputs:
        raise ValueError("Not enough tokens to create a sequence")
    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )
