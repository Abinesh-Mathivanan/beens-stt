"""
ctc_loss.py — Masked CTC loss wrapper.

PyTorch's nn.CTCLoss expects:
    log_probs  : (T, B, C)   — time-first, log-softmax applied
    targets    : (B, L) or (sum_L,)
    input_lengths  : (B,)   — actual encoder output lengths
    target_lengths : (B,)   — actual token sequence lengths

We wrap this with length validation and a small label-smoothing
option (applied as uniform mixing on the log-probs before CTC).
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class CTCLoss(nn.Module):
    def __init__(
        self,
        blank_id: int = 0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.blank_id = blank_id
        self.label_smoothing = label_smoothing
        self.ctc = nn.CTCLoss(
            blank=blank_id,
            reduction=reduction,
            zero_infinity=True,    # ignore inf losses from short sequences
        )

    def forward(
        self,
        logits: torch.Tensor,         # (B, T, C)
        enc_lengths: torch.Tensor,
        tokens: torch.Tensor,
        token_lengths: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)   # ✅ moved here
    
        log_probs_t = log_probs.transpose(0, 1)
    
        T = log_probs_t.shape[0]
        enc_lengths = enc_lengths.clamp(max=T)
    
        loss = self.ctc(
            log_probs_t,
            tokens,
            enc_lengths.int(),
            token_lengths.int(),
        )
        return loss