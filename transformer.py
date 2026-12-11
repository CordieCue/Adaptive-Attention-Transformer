"""Encoder-decoder Transformer with standard or query-adaptive attention."""
from typing import Optional

import torch
from torch import nn

from attention import Attention
from decoder import TransformerDecoder
from encoder import TransformerEncoder
from utils import padding_mask


class Transformer(nn.Module):
    def __init__(self, hidden_dim: int, ff_dim: int, num_heads: int,
                 num_layers: int, max_decoding_len: int, vocab_size: int,
                 padding_idx: int, bos_idx: int, dropout_p: float,
                 tie_output_embedding: bool = True, adaptive: bool = True,
                 eos_idx: int = 1):
        super().__init__()
        if num_layers < 1 or ff_dim < 1 or max_decoding_len < 1:
            raise ValueError("num_layers, ff_dim, and max_decoding_len must be positive")
        self.embed = nn.Embedding(vocab_size, hidden_dim, padding_idx=padding_idx)
        self.encoder = TransformerEncoder(self.embed, ff_dim, hidden_dim, num_heads,
                                          num_layers, dropout_p, adaptive)
        self.decoder = TransformerDecoder(self.embed, ff_dim, hidden_dim, num_heads,
                                          num_layers, vocab_size, dropout_p,
                                          max_decoding_len, tie_output_embedding, adaptive)
        self.padding_idx = padding_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.max_decoding_len = max_decoding_len
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.embed.weight[self.padding_idx].zero_()
            for layer in self.modules():
                if isinstance(layer, Attention):
                    layer.scale_weight.zero_()
                    layer.scale_bias.zero_()

    def encode(self, src_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_mask = padding_mask(src_tokens, self.padding_idx)
        return self.encoder(src_tokens, mask=src_mask), src_mask

    def forward(self, src_tokens: torch.Tensor, tgt_tokens: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits [batch, target_length, vocab]; shift labels outside."""
        memory, src_mask = self.encode(src_tokens)
        tgt_mask = padding_mask(tgt_tokens, self.padding_idx)
        return self.decoder(tgt_tokens, memory, src_mask=src_mask, tgt_mask=tgt_mask)

    @torch.no_grad()
    def greedy_decode(self, src_tokens: torch.Tensor,
                      max_len: Optional[int] = None) -> torch.Tensor:
        """Generate from BOS until every row reaches EOS or max_len is reached."""
        limit = self.max_decoding_len if max_len is None else max_len
        if limit < 1 or limit > self.max_decoding_len:
            raise ValueError("max_len must be between 1 and max_decoding_len")
        was_training = self.training
        self.eval()
        try:
            memory, src_mask = self.encode(src_tokens)
            tokens = torch.full((src_tokens.shape[0], 1), self.bos_idx,
                                dtype=torch.long, device=src_tokens.device)
            finished = torch.zeros(src_tokens.shape[0], dtype=torch.bool,
                                   device=src_tokens.device)
            for _ in range(limit - 1):
                tgt_mask = padding_mask(tokens, self.padding_idx)
                logits = self.decoder(tokens, memory, src_mask=src_mask, tgt_mask=tgt_mask)
                next_token = logits[:, -1].argmax(dim=-1)
                next_token = torch.where(finished, self.padding_idx, next_token)
                tokens = torch.cat((tokens, next_token[:, None]), dim=1)
                finished |= next_token.eq(self.eos_idx)
                if finished.all():
                    break
            return tokens
        finally:
            self.train(was_training)
