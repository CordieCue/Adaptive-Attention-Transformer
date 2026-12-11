"""Standard multi-head attention with an optional query-adaptive logit scale."""
import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout_p: float = 0.0,
                 adaptive: bool = True):
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0 or hidden_dim % num_heads:
            raise ValueError("hidden_dim must be positive and divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.adaptive = adaptive
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout_p)

        # Standard attention uses one fixed 1/sqrt(head_dim) scale. Adaptive
        # attention learns an extra scale for each query token and head.
        # Zero initialization makes the initial model exactly standard attention.
        self.scale_weight = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.scale_bias = nn.Parameter(torch.zeros(num_heads))

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def query_scale(self, query: torch.Tensor) -> torch.Tensor:
        """Return a positive [batch, heads, queries, 1] multiplier in (0, 2)."""
        score = torch.einsum("bhtd,hd->bht", query, self.scale_weight)
        return (1.0 + torch.tanh(score + self.scale_bias[None, :, None])).unsqueeze(-1)

    @staticmethod
    def _allowed_mask(mask: torch.Tensor, batch: int, queries: int,
                      keys: int) -> torch.Tensor:
        """True means a key is visible; accept [B,K], [B,Q,K], or [B,H,Q,K]."""
        if mask.ndim == 2 and mask.shape == (batch, keys):
            return mask[:, None, None, :].bool()
        if mask.ndim == 3 and mask.shape == (batch, queries, keys):
            return mask[:, None, :, :].bool()
        if mask.ndim == 4 and mask.shape[0] == batch and mask.shape[-2:] == (queries, keys):
            return mask.bool()
        raise ValueError("mask must have shape [B,K], [B,Q,K], or [B,H,Q,K]")

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None, causal: bool = False,
                adaptive: Optional[bool] = None, return_attention: bool = False):
        if x.ndim != 3 or x.shape[-1] != self.hidden_dim:
            raise ValueError("x must have shape [batch, queries, hidden_dim]")
        if causal and context is not None:
            raise ValueError("causal masking is only supported for self-attention")
        context = x if context is None else context
        if context.ndim != 3 or context.shape[0] != x.shape[0] or context.shape[-1] != self.hidden_dim:
            raise ValueError("context must have shape [batch, keys, hidden_dim]")

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(context))
        v = self._split_heads(self.v_proj(context))
        logits = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        use_adaptive = self.adaptive if adaptive is None else adaptive
        if use_adaptive:
            logits = logits * self.query_scale(q)

        batch, _, queries, keys = logits.shape
        if mask is not None:
            logits = logits.masked_fill(~self._allowed_mask(mask, batch, queries, keys), float("-inf"))
        if causal:
            future = torch.ones(queries, keys, device=x.device, dtype=torch.bool).tril()
            logits = logits.masked_fill(~future, float("-inf"))
        weights = torch.nan_to_num(F.softmax(logits, dim=-1), nan=0.0)
        values = self.dropout(weights) @ v
        output = self.o_proj(values.transpose(1, 2).contiguous().reshape(batch, queries, self.hidden_dim))
        return (output, weights) if return_attention else output
