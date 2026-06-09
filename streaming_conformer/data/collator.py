"""
collator.py — Batching and padding for CTC training.

CTC requires:
  - log_mel     : (B, F, T_max)         — padded to longest in batch
  - mel_lengths : (B,)                  — actual T per utterance (before subsamp)
  - tokens      : (B, L_max)            — padded with pad_id
  - token_lengths: (B,)                 — actual token count per utterance

The encoder output lengths (after 4x subsampling) are computed as:
    enc_len = mel_len // 4
"""

from __future__ import annotations
from typing import Dict, List

import torch
from torch.nn.utils.rnn import pad_sequence


class IndicCollator:
    """
    Callable collator for use with DataLoader(collate_fn=...).

    Args:
        pad_id : token ID used to pad token sequences (usually 0 = <pad>)
    """

    def __init__(self, pad_id: int = 0):
        self.pad_id = pad_id

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Args:
            batch: list of dicts from IndicASRDataset.__getitem__

        Returns dict with keys:
            log_mel        : (B, F, T_max)   — zero-padded mel spectrograms
            mel_lengths    : (B,)            — actual mel time lengths
            enc_lengths    : (B,)            — mel_lengths // 4 (after subsampling)
            tokens         : (B, L_max)      — pad_id padded token sequences
            token_lengths  : (B,)            — actual token lengths
        """
        # Sort by mel length descending (helps pack_padded if used later)
        batch = sorted(batch, key=lambda x: x["mel_len"], reverse=True)

        mel_list   = [item["log_mel"]   for item in batch]    # list of (F, T_i)
        token_list = [item["token_ids"] for item in batch]    # list of (L_i,)
        mel_lens   = torch.tensor([item["mel_len"]   for item in batch], dtype=torch.long)
        tok_lens   = torch.tensor([item["token_len"] for item in batch], dtype=torch.long)

        # Pad mel spectrograms along time axis
        # Each is (F, T_i) — pad to (F, T_max)
        T_max = mel_lens.max().item()
        F = mel_list[0].shape[0]
        B = len(mel_list)

        log_mel_padded = torch.zeros(B, F, T_max, dtype=torch.float32)
        for i, mel in enumerate(mel_list):
            log_mel_padded[i, :, :mel.shape[1]] = mel

        # Pad token sequences
        tokens_padded = pad_sequence(
            token_list,
            batch_first=True,
            padding_value=self.pad_id,
        )   # (B, L_max)

        # Encoder output lengths after Conv2d subsampling.
        # Each Conv2d: out = floor((in + 2*pad - kernel) / stride) + 1
        #            = floor((T + 2 - 3) / 2) + 1 = floor((T-1)/2) + 1
        # Two layers: apply formula twice. NOT the same as T//4.
        def conv2d_out(t):
            return (t.long() + 2*1 - 3) // 2 + 1

        enc_lengths = conv2d_out(conv2d_out(mel_lens))

        return {
            "log_mel":       log_mel_padded,   # (B, F, T_max)
            "mel_lengths":   mel_lens,          # (B,)
            "enc_lengths":   enc_lengths,       # (B,)  — for CTC loss
            "tokens":        tokens_padded,     # (B, L_max)
            "token_lengths": tok_lens,          # (B,)  — for CTC loss
        }