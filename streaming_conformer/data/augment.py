"""
augment.py — SpecAugment for log-mel spectrograms.

SpecAugment (Park et al., 2019) applies two types of masking directly
on the log-mel tensor (B, F, T) BEFORE subsampling:

  1. Frequency masking: zero out f consecutive mel bins starting at f0
         f  ~ Uniform(0, F_param)
         f0 ~ Uniform(0, F - f)

  2. Time masking: zero out t consecutive frames starting at t0
         t  ~ Uniform(0, min(T_param, ratio * T))
         t0 ~ Uniform(0, T - t)

Both are applied in-place on the batch for efficiency.
No learnable parameters.
"""

import torch
import torch.nn as nn


class SpecAugment(nn.Module):
    """
    Args:
        freq_mask_param  : F — max mel bins per frequency mask
        time_mask_param  : T — max frames per time mask (before ratio clamp)
        n_freq_masks     : number of frequency masks applied per utterance
        n_time_masks     : number of time masks applied per utterance
        time_mask_ratio  : time mask width clamped to ratio * T (prevents masking whole utt)
        mask_value       : value to fill masked regions (0.0 = silence in log-mel)
    """

    def __init__(
        self,
        freq_mask_param: int = 27,
        time_mask_param: int = 100,
        n_freq_masks: int = 2,
        n_time_masks: int = 2,
        time_mask_ratio: float = 0.05,
        mask_value: float = 0.0,
    ):
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks
        self.time_mask_ratio = time_mask_ratio
        self.mask_value = mask_value

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            log_mel: (B, F, T)
        Returns:
            augmented: (B, F, T)  — same shape, some regions zeroed
        """
        # Work on a clone to avoid in-place issues with autograd
        x = log_mel.clone()
        B, F, T = x.shape

        # ── Frequency masking ────────────────────────────────────────────────
        for _ in range(self.n_freq_masks):
            # Sample mask width for each item in batch independently
            f = torch.randint(0, self.freq_mask_param + 1, (B,))
            f0 = torch.tensor([
                torch.randint(0, max(F - fi.item(), 1), (1,)).item()
                for fi in f
            ])
            for b in range(B):
                if f[b] > 0:
                    x[b, f0[b]:f0[b] + f[b], :] = self.mask_value

        # ── Time masking ─────────────────────────────────────────────────────
        for _ in range(self.n_time_masks):
            # Clamp mask width by ratio to avoid masking the whole utterance
            t_max = min(self.time_mask_param, int(self.time_mask_ratio * T))
            t_max = max(t_max, 1)
            t = torch.randint(0, t_max + 1, (B,))
            t0 = torch.tensor([
                torch.randint(0, max(T - ti.item(), 1), (1,)).item()
                for ti in t
            ])
            for b in range(B):
                if t[b] > 0:
                    x[b, :, t0[b]:t0[b] + t[b]] = self.mask_value

        return x