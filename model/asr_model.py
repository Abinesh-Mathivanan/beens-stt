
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
        )
        self.ctc_head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        waveform: torch.Tensor,
        cache: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, dict]:
    
        x = self.frontend(waveform)                    # (B, T//4, d_model)
        x, new_cache = self.encoder(x, cache=cache)    # (B, T//4, d_model)
        logits = self.ctc_head(x)                      # (B, T//4, vocab_size)
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs, new_cache