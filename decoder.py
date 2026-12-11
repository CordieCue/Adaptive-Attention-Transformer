"""Autoregressive decoder with masked self-attention and encoder cross-attention."""
import math
from typing import Optional

import torch
from torch import nn

from attention import Attention
from positional_encoding import SinEncoding


class DecoderBlock(nn.Module):
    def __init__(self, hidden_dim: int, ff_dim: int, num_heads: int,
                 dropout_p: float, adaptive: bool = True):
        super().__init__()
        self.self_attention = Attention(hidden_dim, num_heads, dropout_p, adaptive)
        self.cross_attention = Attention(hidden_dim, num_heads, dropout_p, adaptive)
        self.ff = nn.Sequential(nn.Linear(hidden_dim, ff_dim), nn.ReLU(),
                                nn.Linear(ff_dim, hidden_dim))
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x: torch.Tensor, memory: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.self_attention(x, mask=tgt_mask, causal=True)))
        x = self.norm2(x + self.dropout(self.cross_attention(x, context=memory, mask=src_mask)))
        return self.norm3(x + self.dropout(self.ff(x)))


class TransformerDecoder(nn.Module):
    def __init__(self, embedding: nn.Embedding, ff_dim: int, hidden_dim: int,
                 num_heads: int, num_layers: int, vocab_size: int,
                 dropout_p: float, max_decoding_len: int,
                 tie_output_embedding: bool = True, adaptive: bool = True):
        super().__init__()
        self.embed = embedding
        self.hidden_dim = hidden_dim
        self.positional_encoding = SinEncoding(hidden_dim, max_len=max_decoding_len)
        self.dropout = nn.Dropout(dropout_p)
        self.decoder_blocks = nn.ModuleList(
            DecoderBlock(hidden_dim, ff_dim, num_heads, dropout_p, adaptive)
            for _ in range(num_layers)
        )
        self.output_layer = nn.Linear(hidden_dim, vocab_size, bias=False)
        if tie_output_embedding:
            self.output_layer.weight = self.embed.weight

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.dropout(self.positional_encoding(self.embed(tokens) * math.sqrt(self.hidden_dim)))
        for block in self.decoder_blocks:
            x = block(x, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        return self.output_layer(x)
