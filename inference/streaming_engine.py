from typing import Optional
import torch
from dataclasses import dataclass, field


from ..model.asr_model import StreamingASR


@dataclass
class StreamingCache:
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
    def __init__(
        self,
        model: StreamingASR,
        chunk_size_samples: int = 16000,   # 1 second at 16kHz
        max_cache_len: Optional[int] = None,  # None = unlimited (grows linearly)
        device: str = "cpu",
    ):
        self.model = model.eval().to(device)
        self.chunk_size = chunk_size_samples
        self.max_cache_len = max_cache_len
        self.device = device

    def init_cache(self) -> StreamingCache:
        return StreamingCache()

    @torch.no_grad()
    def infer_chunk(
        self,
        audio_chunk: torch.Tensor,
        cache: StreamingCache,
    ) -> tuple[torch.Tensor, StreamingCache]:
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

        return {
            "n_layers": n_layers,
            "total_encoder_frames_processed": cache.total_frames_processed,
            "attn_cache_per_layer": attn_info,
            "conv_cache_per_layer": conv_info,
            "audio_buffer_samples": (
                cache.audio_buffer.shape[1] if cache.audio_buffer is not None else 0
            ),
        }