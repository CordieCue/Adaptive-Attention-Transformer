"""Show how the same projections behave with fixed and adaptive attention scales."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import Attention  # noqa: E402


def main() -> None:
    torch.manual_seed(3)
    layer = Attention(hidden_dim=8, num_heads=2, dropout_p=0.0)
    tokens = torch.randn(1, 3, 8)
    _, standard = layer(tokens, adaptive=False, return_attention=True)

    # A fresh model starts at scale 1. These hand-set weights illustrate what
    # training can learn: different query/head combinations sharpen or flatten.
    with torch.no_grad():
        layer.scale_weight[0].fill_(0.7)
        layer.scale_weight[1].fill_(-0.7)
    _, adaptive = layer(tokens, return_attention=True)
    query = layer._split_heads(layer.q_proj(tokens))
    print("query scales [heads, queries]:")
    print(layer.query_scale(query)[0, :, :, 0].detach().round(decimals=3))
    print("standard weights for first query:")
    print(standard[0, :, 0].detach().round(decimals=3))
    print("adaptive weights for first query:")
    print(adaptive[0, :, 0].detach().round(decimals=3))


if __name__ == "__main__":
    main()
