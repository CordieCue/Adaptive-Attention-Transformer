"""Encoder stack: embedding, positions, self-attention, and feed-forward blocks."""
import math
from typing import Optional

import torch
from torch import nn

from attention import Attention
from positional_encoding import SinEncoding


class EncoderBlock(nn.Module):
    def __init__(self, hidden_dim: int, ff_dim: int, num_heads: int,
                 dropout_p: float, adaptive: bool = True):
        super().__init__()
        self.attention = Attention(hidden_dim, num_heads, dropout_p, adaptive)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(nn.Linear(hidden_dim, ff_dim), nn.ReLU(),
                                nn.Linear(ff_dim, hidden_dim))
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.attention(x, mask=mask)))
        return self.norm2(x + self.dropout(self.ff(x)))


class TransformerEncoder(nn.Module):
    def __init__(self, embedding: nn.Embedding, ff_dim: int, hidden_dim: int,
                 num_heads: int, num_layers: int, dropout_p: float,
                 adaptive: bool = True):
        super().__init__()
        self.embed = embedding
        self.hidden_dim = hidden_dim
        self.positional_encoding = SinEncoding(hidden_dim)
        self.dropout = nn.Dropout(dropout_p)
        self.encoder_blocks = nn.ModuleList(
            EncoderBlock(hidden_dim, ff_dim, num_heads, dropout_p, adaptive)
            for _ in range(num_layers)
        )

    def forward(self, tokens: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.dropout(self.positional_encoding(self.embed(tokens) * math.sqrt(self.hidden_dim)))
        for block in self.encoder_blocks:
            x = block(x, mask=mask)
        return x
