"""
asr_model.py — Full Streaming ASR Model

Combines:
    AudioFrontend (Mel + Conv2dSubsampling) → ConformerEncoder → CTC head

Input/output shapes for a 1-second clip (B=1):
    waveform : (1, 16000)
    -> mel    : (1, 80, 100)       [100 frames @ 10ms]
    -> subsamp: (1, 25, 256)       [25 frames @ 40ms, d_model=256]
    -> encoder: (1, 25, 256)       [same shape, contextualised]
    -> logits : (1, 25, vocab_size)
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .frontend import AudioFrontend
from .conformer import ConformerEncoder


class StreamingASR(nn.Module):
    def __init__(
        self,
        vocab_size: int = 1024,
        sample_rate: int = 16000,
        n_mels: int = 80,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 12,
        conv_kernel_size: int = 31,
        ff_expansion: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.frontend = AudioFrontend(
            sample_rate=sample_rate,
            n_mels=n_mels,
            d_model=d_model,
        )
        self.encoder = ConformerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ff_expansion=ff_expansion,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            causal=True,
            use_gradient_checkpointing=True,
        )
        self.ctc_head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        waveform: torch.Tensor,
        cache: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            waveform : (B, n_samples)
            cache    : streaming cache (None = non-streaming / training)

        Returns:
            logits   : (B, T_out, vocab_size)
            new_cache: updated cache
        """
        x = self.frontend(waveform)                    # (B, T//4, d_model)
        x, new_cache = self.encoder(x, cache=cache)    # (B, T//4, d_model)
        logits = self.ctc_head(x)                      # (B, T//4, vocab_size)
        return logits, new_cache