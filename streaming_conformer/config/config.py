"""
config.py — Single source of truth for all hyperparameters.
"""

from __future__ import annotations
import os
import yaml
from dataclasses import dataclass, field, asdict
from typing import Optional, List


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400
    f_min: float = 80.0
    f_max: float = 7600.0
    max_duration_sec: float = 20.0
    min_duration_sec: float = 0.5


@dataclass
class SpecAugConfig:
    enabled: bool = True
    freq_mask_param: int = 27
    time_mask_param: int = 100
    n_freq_masks: int = 2
    n_time_masks: int = 2
    time_mask_ratio: float = 0.05


@dataclass
class ModelConfig:
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 12
    conv_kernel_size: int = 31
    ff_expansion: int = 4
    dropout: float = 0.1
    # Vocab size is set automatically from the tokenizer at runtime.
    # IndicBERT-v3 uses Gemma-3 vocabulary: 256,000 tokens.
    vocab_size: int = 256


@dataclass
class TokenizerConfig:
    # AI4Bharat IndicVoices SentencePiece BPE tokenizer (vocab=256)
    # Download: bash streaming_conformer/scripts/download_tokenizer.sh
    model_path: str = "tokenizer/ta_256/tokenizer.model"
    # Kept for API compatibility
    model_id: str = "ai4bharat/IndicBERT-v3-1B"
    cache_dir: Optional[str] = None
    char_level: bool = False
    char_vocab_path: str = "tokenizer/char_vocab.json"
    # Filled automatically at runtime from loaded tokenizer
    vocab_size: int = 256
    blank_id: int = 0


@dataclass
class OptimizerConfig:
    lr: float = 5e-4
    weight_decay: float = 1e-6
    betas: List[float] = field(default_factory=lambda: [0.9, 0.98])
    eps: float = 1e-9
    warmup_steps: int = 10_000
    max_steps: int = 200_000
    scheduler: str = "warmup_cosine"


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "indic-asr"
    run_name: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    log_every_n_steps: int = 50


@dataclass
class TrainingConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    spec_aug: SpecAugConfig = field(default_factory=SpecAugConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    # ── HuggingFace dataset ────────────────────────────────────────────────
    hf_languages: List[str] = field(default_factory=lambda: ["tamil"])
    hf_token: Optional[str] = None
    hf_streaming: bool = False
    train_limit: Optional[int] = None
    val_limit: Optional[int] = 500

    # ── Training ────────────────────────────────────────────────────────────
    batch_size: int = 16
    accum_steps: int = 1
    grad_clip: float = 1.0
    num_workers: int = 4
    device: str = "cuda"
    mixed_precision: bool = True
    seed: int = 42

    # ── Logging & checkpointing ──────────────────────────────────────────────
    output_dir: str = "runs/exp001"
    log_every_n_steps: int = 50
    eval_every_n_steps: int = 500
    save_every_n_steps: int = 1000
    keep_last_n_ckpts: int = 3

    @classmethod
    def from_yaml(cls, path: str) -> TrainingConfig:
        with open(path) as f:
            d = yaml.safe_load(f)
        cfg = cls()
        _sub_configs = {"audio", "spec_aug", "model", "tokenizer", "optimizer", "wandb"}
        for key, val in d.items():
            if key in _sub_configs and isinstance(val, dict):
                sub = getattr(cfg, key)
                for k, v in val.items():
                    setattr(sub, k, v)
            elif hasattr(cfg, key):
                setattr(cfg, key, val)
        return cfg

    def to_yaml(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)

    def validate(self):
        assert self.hf_languages, "hf_languages must be a non-empty list"
        # vocab_size is synced from tokenizer at runtime in train.py