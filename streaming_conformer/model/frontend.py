"""
frontend.py — Mel Spectrogram + Conv Subsampling

Shape walkthrough (concrete numbers for a 1-second clip):
  raw audio   : (B, 16000)          — 16 kHz, 1 second
  after STFT  : (B, n_mels, T)      — T = ~100 frames at 10ms hop
  after subsamp: (B, d_model, T//4) — 4x time reduction via 2 conv layers

Subsampling is PURE CONVOLUTION along the time axis.
Each Conv2d with stride=2 halves T. Two stacked → T//4.
"""

import torch
import torch.nn as nn
import torchaudio


class MelFrontend(nn.Module):
    """
    Converts raw waveform → mel spectrogram → log-compressed features.

    MelSpectrogram params (concrete):
      sample_rate : 16000
      n_fft       : 512    (FFT window length in samples = 32ms at 16kHz)
      hop_length  : 160    (step between frames = 10ms at 16kHz)
      win_length  : 400    (analysis window = 25ms)
      n_mels      : 80     (mel filterbank bins)
      f_min       : 80 Hz
      f_max       : 7600 Hz

    Output: log(mel + 1e-6), shape (B, 80, T)
    T = (n_samples - n_fft) // hop_length + 1  ≈ n_samples / hop_length
    For 16000 samples → T ≈ 100 frames
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 80,
        f_min: float = 80.0,
        f_max: float = 7600.0,
    ):
        super().__init__()
        self.hop_length = hop_length
        self.n_mels = n_mels

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0,            # energy spectrogram
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, n_samples)
        Returns:
            log_mel: (B, n_mels, T)   e.g. (B, 80, 100)
        """
        mel = self.mel(waveform)                   # (B, n_mels, T)
        log_mel = torch.log(mel + 1e-6)            # log compression
        return log_mel


class Conv2dSubsampling(nn.Module):
    """
    Reduces time dimension by 4x using two strided Conv2d layers.

    WHY Conv2d for a 1D time signal?
    The mel spectrogram is treated as a 2D image: (freq_bins, time_frames).
    Each conv kernel slides over both freq and time simultaneously,
    learning local spectro-temporal patterns before feeding the conformer.

    Architecture:
        Input  : (B, 1, n_mels, T)           — 1 "channel" (grayscale)
        Conv1  : kernel (3,3), stride (2,2)  → (B, 256, n_mels//2, T//2)
        Conv2  : kernel (3,3), stride (2,2)  → (B, 256, n_mels//4, T//4)
        Flatten freq into channels           → (B, T//4, 256 * n_mels//4)
        Linear projection                    → (B, T//4, d_model)

    Exact filter params for Conv1 (same for Conv2):
        in_channels  : 1   (or 256 for Conv2)
        out_channels : 256
        kernel_size  : (3, 3)   — 3 mel bins × 3 time frames
        stride       : (2, 2)   — halves both freq and time
        padding      : (1, 1)   — 'same' padding to control output size

    After two such layers:
        freq : n_mels → n_mels//2 → n_mels//4   (80 → 40 → 20)
        time : T      → T//2      → T//4         (100 → 50 → 25)
    """

    def __init__(self, n_mels: int = 80, d_model: int = 256, conv_channels: int = 256):
        super().__init__()
        self.n_mels = n_mels
        self.d_model = d_model

        # ── Conv block 1 ──────────────────────────────────────────────────────
        # Input  shape : (B, 1,            n_mels,   T)
        # Output shape : (B, conv_channels, n_mels//2, T//2)
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=conv_channels,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
        )

        # ── Conv block 2 ──────────────────────────────────────────────────────
        # Input  shape : (B, conv_channels, n_mels//2, T//2)
        # Output shape : (B, conv_channels, n_mels//4, T//4)
        self.conv2 = nn.Conv2d(
            in_channels=conv_channels,
            out_channels=conv_channels,
            kernel_size=(3, 3),
            stride=(2, 2),
            padding=(1, 1),
        )

        self.relu = nn.ReLU()

        # After flattening freq dimension:
        # Each time step has conv_channels * (n_mels // 4) features
        freq_after_subsamp = n_mels // 4          # 80 // 4 = 20
        self.linear = nn.Linear(conv_channels * freq_after_subsamp, d_model)

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            log_mel: (B, n_mels, T)   e.g. (B, 80, 100)
        Returns:
            x: (B, T//4, d_model)     e.g. (B, 25, 256)
        """
        # Add channel dim for Conv2d
        x = log_mel.unsqueeze(1)              # (B, 1, n_mels, T)

        x = self.relu(self.conv1(x))          # (B, 256, n_mels//2, T//2)
        x = self.relu(self.conv2(x))          # (B, 256, n_mels//4, T//4)

        B, C, F, T_sub = x.shape             # B, 256, 20, 25

        # Permute to (B, T//4, C, F) then flatten C and F
        x = x.permute(0, 3, 1, 2)            # (B, T//4, C, F)
        x = x.reshape(B, T_sub, C * F)       # (B, T//4, 256*20 = 5120)

        x = self.linear(x)                    # (B, T//4, d_model)
        return x


class AudioFrontend(nn.Module):
    """Combines MelFrontend + Conv2dSubsampling into one module."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        d_model: int = 256,
        hop_length: int = 160,
    ):
        super().__init__()
        self.mel_frontend = MelFrontend(
            sample_rate=sample_rate,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.subsampling = Conv2dSubsampling(n_mels=n_mels, d_model=d_model)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, n_samples)
        Returns:
            x: (B, T//4, d_model)
        """
        log_mel = self.mel_frontend(waveform)   # (B, 80, T)
        x = self.subsampling(log_mel)           # (B, T//4, d_model)
        return x