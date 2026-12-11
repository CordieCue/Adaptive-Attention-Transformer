"""Small mask helpers for the encoder-decoder Transformer."""
import torch


def construct_future_mask(seq_len: int, device=None) -> torch.Tensor:
    """True at positions the decoder may attend to, including itself."""
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    return torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()


def padding_mask(tokens: torch.Tensor, padding_idx: int) -> torch.Tensor:
    """True for actual tokens; shape [batch, sequence]."""
    return tokens.ne(padding_idx)
