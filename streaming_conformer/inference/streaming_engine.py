from typing import Optional, Tuple
"""
streaming_engine.py — Streaming Inference with KV Cache

This file answers the core questions:
  1. How does KV cache pass around?
  2. What is cached vs recomputed as audio arrives?
  3. What happens with 1s of audio, then 2s more?

───────────────────────────────────────────────────────────────
AUDIO TIMELINE (with concrete sample counts):
───────────────────────────────────────────────────────────────

  hop_length = 160 samples (10ms per mel frame)
  subsampling factor = 4x  → 1 encoder frame = 40ms = 640 samples

  Chunk 1: 1 second = 16,000 samples
    → mel frames     : 16000 / 160 = 100 mel frames
    → encoder frames : 100 / 4     = 25 encoder frames

  Chunk 2: 2 more seconds = 32,000 samples
    → mel frames     : 32000 / 160 = 200 mel frames
    → encoder frames : 200 / 4     = 50 encoder frames

───────────────────────────────────────────────────────────────
WHAT IS CACHED vs RECOMPUTED:
───────────────────────────────────────────────────────────────

  ┌──────────────────┬─────────────────────────────────────────────┐
  │ Component        │ Streaming behaviour                         │
  ├──────────────────┼─────────────────────────────────────────────┤
  │ Mel spectrogram  │ Recomputed for new audio only.              │
  │                  │ (can optionally cache last n_fft samples     │
  │                  │  to avoid boundary artefacts)               │
  ├──────────────────┼─────────────────────────────────────────────┤
  │ Conv2d subsampl. │ Recomputed for new frames only.             │
  │                  │ (stateless; past output not needed)         │
  ├──────────────────┼─────────────────────────────────────────────┤
  │ Attention KV     │ CACHED. K and V tensors from all past       │
  │                  │ encoder frames are stored per layer.        │
  │                  │ New Q attends to (past K,V) + (new K,V).   │
  │                  │ Past K,V are NOT recomputed.                │
  ├──────────────────┼─────────────────────────────────────────────┤
  │ Depthwise Conv   │ CACHED as a rolling buffer of last          │
  │                  │ (kernel_size - 1) frames per layer.         │
  │                  │ Prepended to new frames before convolution. │
  └──────────────────┴─────────────────────────────────────────────┘

  Attention KV cache size (per layer, per chunk):
    Layer i KV cache after chunk 1: (B, 25, d_model) each for K and V
    Layer i KV cache after chunk 2: (B, 75, d_model) each (25 + 50)

  Conv cache size (fixed, per layer):
    Always (B, kernel_size - 1, d_model) = (B, 30, 256) for kernel_size=31
    Slides forward: only the last 30 encoder frames are kept.

───────────────────────────────────────────────────────────────
ATTENTION KV CACHE: HOW IT WORKS
───────────────────────────────────────────────────────────────

  Training (full sequence, T=75 frames after 3 seconds):
    Q = K = V = x  shape (B, 75, d_model)
    Attention: Q @ K^T → (B, 75, 75) scores → softmax → (B, 75, d_model)

  Streaming chunk 2 (50 new frames, 25 cached):
    Q   = new_x                shape (B, 50, d_model)
    K   = cat([cached_K, new_K]) shape (B, 75, d_model)   ← no recompute of past!
    V   = cat([cached_V, new_V]) shape (B, 75, d_model)
    Attention: Q @ K^T → (B, 50, 75) scores → softmax → (B, 50, d_model)

  Only 50 new Q vectors are computed; past 25 K,V are reused as-is.

───────────────────────────────────────────────────────────────
MEMORY GROWTH (unbounded KV cache):
───────────────────────────────────────────────────────────────

  After N seconds: KV cache size = N * 25 encoder frames / second
  This grows linearly. For long streams, use max_cache_len to drop old frames.
"""

import torch
from dataclasses import dataclass, field


from ..model.asr_model import StreamingASR


@dataclass
class StreamingCache:
    """
    Holds all state needed between audio chunks.

    attn_cache : list of dicts (one per conformer layer)
        Each dict: {'k': (B, T_past, d_model), 'v': (B, T_past, d_model)}

    conv_cache : list of tensors (one per conformer layer)
        Each tensor: (B, kernel_size-1, d_model)

    audio_buffer: leftover samples that don't complete a chunk
        (B, leftover_samples)

    total_frames_processed: cumulative encoder frame count (for diagnostics)
    """
    attn_cache: list = field(default_factory=list)
    conv_cache: list = field(default_factory=list)
    audio_buffer: Optional[torch.Tensor] = None
    total_frames_processed: int = 0

    def to_model_cache(self) -> Optional[dict]:
        if not self.attn_cache:
            return None
        return {'attn': self.attn_cache, 'conv': self.conv_cache}

    def update_from_model_cache(self, model_cache: dict, max_cache_len: Optional[int] = None):
        attn_caches = model_cache['attn']
        conv_caches = model_cache['conv']

        if max_cache_len is not None:
            # Trim oldest attention frames to cap memory
            trimmed_attn = []
            for ac in attn_caches:
                if ac and 'k' in ac:
                    k = ac['k'][:, -max_cache_len:, :]
                    v = ac['v'][:, -max_cache_len:, :]
                    trimmed_attn.append({'k': k, 'v': v})
                else:
                    trimmed_attn.append(ac)
            self.attn_cache = trimmed_attn
        else:
            self.attn_cache = attn_caches

        self.conv_cache = conv_caches  # conv cache is always fixed size


class StreamingInferenceEngine:
    """
    Manages streaming inference: audio chunks → encoder output.

    Usage:
        engine = StreamingInferenceEngine(model)
        cache  = engine.init_cache()

        # chunk 1: 1 second of audio
        out1, cache = engine.infer_chunk(audio_1s, cache)

        # chunk 2: 2 more seconds
        out2, cache = engine.infer_chunk(audio_2s, cache)

        # outputs are concatenable: full_output = cat([out1, out2], dim=1)
    """

    def __init__(
        self,
        model: StreamingASR,
        chunk_size_samples: int = 16000,   # 1 second at 16kHz
        max_cache_len: Optional[int] = None,  # None = unlimited (grows linearly)
        device: str = "cuda",
    ):
        self.model = model.eval().to(device)
        self.chunk_size = chunk_size_samples
        self.max_cache_len = max_cache_len
        self.device = device

    def init_cache(self) -> StreamingCache:
        """Create a fresh cache for a new audio stream."""
        return StreamingCache()

    @torch.no_grad()
    def infer_chunk(
        self,
        audio_chunk: torch.Tensor,
        cache: StreamingCache,
    ) -> Tuple[torch.Tensor, StreamingCache]:
        """
        Process one audio chunk and update cache.

        Args:
            audio_chunk : (B, n_samples) — new audio samples
            cache       : current streaming cache

        Returns:
            log_probs   : (B, T_new_frames, vocab_size)
            cache       : updated cache

        What happens internally:
            1. Optionally prepend leftover audio from previous chunk.
            2. Compute mel spectrogram for new samples only.
            3. Subsampling (conv2d, stateless) on new mel frames.
            4. Conformer layers:
               a. Attention: Q from new frames, K/V from cache + new frames.
               b. Conv: prepend conv_cache (K-1 frames), convolve, trim.
            5. Update cache with new K, V tensors and new conv rolling buffer.
            6. Return output for new frames only.
        """
        audio_chunk = audio_chunk.to(self.device)

        # Prepend leftover audio buffer if any
        if cache.audio_buffer is not None:
            audio_chunk = torch.cat([cache.audio_buffer, audio_chunk], dim=1)

        # Handle chunks that aren't a multiple of 640 (subsampling factor * hop)
        # 640 samples = 4 encoder frames * 160 hop = 1 encoder frame input
        n_samples = audio_chunk.shape[1]
        leftover = n_samples % 640
        if leftover > 0:
            cache.audio_buffer = audio_chunk[:, -leftover:]
            audio_chunk = audio_chunk[:, :-leftover]
        else:
            cache.audio_buffer = None

        if audio_chunk.shape[1] == 0:
            # Not enough audio for even one encoder frame
            return None, cache

        model_cache = cache.to_model_cache()
        log_probs, new_model_cache = self.model(audio_chunk, cache=model_cache)

        cache.update_from_model_cache(new_model_cache, self.max_cache_len)

        n_new_frames = log_probs.shape[1]
        cache.total_frames_processed += n_new_frames

        return log_probs, cache

    def cache_summary(self, cache: StreamingCache) -> dict:
        """
        Returns a human-readable summary of cache memory usage.
        Useful for debugging and understanding what's stored.
        """
        if not cache.attn_cache:
            return {"status": "empty cache"}

        n_layers = len(cache.attn_cache)
        attn_info = []
        for i, ac in enumerate(cache.attn_cache):
            if ac and 'k' in ac:
                k_shape = tuple(ac['k'].shape)
                attn_info.append({"layer": i, "k_shape": k_shape, "v_shape": k_shape})

        conv_info = []
        for i, cc in enumerate(cache.conv_cache):
            if cc is not None:
                conv_info.append({"layer": i, "shape": tuple(cc.shape)})

        return {@
            "n_layers": n_layers,
            "total_encoder_frames_processed": cache.total_frames_processed,
            "attn_cache_per_layer": attn_info,
            "conv_cache_per_layer": conv_info,
            "audio_buffer_samples": (
                cache.audio_buffer.shape[1] if cache.audio_buffer is not None else 0
            ),
        }