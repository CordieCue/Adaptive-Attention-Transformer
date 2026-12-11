"""Sinusoidal token positions for batch-first [batch, sequence, hidden] tensors."""
import math

import torch
from torch import nn


class SinEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_len: int = 5000):
        super().__init__()
        if hidden_dim < 1 or max_len < 1:
            raise ValueError("hidden_dim and max_len must be positive")
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, hidden_dim, 2, dtype=torch.float32)
                                * (-math.log(10000.0) / hidden_dim))
        encoding = torch.zeros(1, max_len, hidden_dim)
        encoding[0, :, 0::2] = torch.sin(positions * frequencies)
        encoding[0, :, 1::2] = torch.cos(positions * frequencies[:hidden_dim // 2])
        self.register_buffer("pos_emb", encoding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.pos_emb.shape[1]:
            raise ValueError("sequence is longer than max_len")
        return x + self.pos_emb[:, :x.shape[1]].to(dtype=x.dtype)
