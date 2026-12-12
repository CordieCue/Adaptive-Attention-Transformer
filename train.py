"""Tiny copy-task sanity check for the encoder-decoder Transformer."""
import argparse

import torch
from torch import nn

from transformer import Transformer


def train_copy_task(steps: int = 100, device: str = "cpu", adaptive: bool = True,
                    verbose: bool = True) -> dict:
    """Overfit one synthetic batch; return losses and three generated sequences."""
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.manual_seed(0)
    device = torch.device(device)
    content = torch.randint(4, 16, (8, 4), device=device)
    source = torch.cat((torch.zeros(8, 1, dtype=torch.long, device=device), content,
                        torch.ones(8, 1, dtype=torch.long, device=device)), dim=1)
    decoder_input = source[:, :-1]
    labels = source[:, 1:]
    model = Transformer(hidden_dim=32, ff_dim=64, num_heads=4, num_layers=1,
                        max_decoding_len=8, vocab_size=16, padding_idx=2, bos_idx=0,
                        dropout_p=0.0, adaptive=adaptive).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=2)
    losses = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(source, decoder_input)
        loss = criterion(logits.reshape(-1, 16), labels.reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    predictions = model.greedy_decode(source[:3], max_len=7).tolist()
    examples = [dict(source=row.tolist(), prediction=prediction)
                for row, prediction in zip(source[:3], predictions)]
    result = dict(initial_loss=losses[0], final_loss=losses[-1],
                  source=examples[0]["source"], prediction=examples[0]["prediction"],
                  examples=examples)
    if verbose:
        print(f"attention: {'adaptive' if adaptive else 'standard'}")
        print(f"loss: {result['initial_loss']:.3f} -> {result['final_loss']:.3f}")
        for i, example in enumerate(examples, 1):
            print(f"example {i}: {example['source']} -> {example['prediction']}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--standard", action="store_true",
                        help="use fixed scaled dot-product attention")
    args = parser.parse_args()
    train_copy_task(args.steps, args.device, adaptive=not args.standard)


if __name__ == "__main__":
    main()
