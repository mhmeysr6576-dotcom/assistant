from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .model import TinyTransformerLM
from .tokenizer import CharacterTokenizer


@torch.no_grad()
def generate(
    model: TinyTransformerLM,
    tokenizer: CharacterTokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 0.8,
    stop_on_blank_line: bool = False,
) -> str:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must not be negative")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    tokens = tokenizer.encode(prompt)
    if not tokens:
        raise ValueError("Prompt must not be empty")
    generated = list(tokens)
    device = next(model.parameters()).device
    for _ in range(max_new_tokens):
        context = generated[-model.config.max_seq_len :]
        input_ids = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(input_ids)[:, -1, :] / temperature
        probabilities = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1).item()
        generated.append(next_token)
        if stop_on_blank_line and "\n\n" in tokenizer.decode(generated[len(tokens) :]):
            break
    return tokenizer.decode(generated)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text with a local checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--stop-on-blank-line", action="store_true")
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        model, tokenizer = load_checkpoint(args.checkpoint, device=args.device)
        text = generate(
            model,
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_on_blank_line=args.stop_on_blank_line,
        )
    except ValueError as error:
        parser.error(str(error))
    print(text)


if __name__ == "__main__":
    main()
