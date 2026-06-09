"""
train.py — Main training entry point.

Usage:
    python -m streaming_conformer.scripts.train --config config/default.yaml

    # CLI overrides (no YAML edit needed for quick experiments):
    python -m streaming_conformer.scripts.train \
        --config config/default.yaml \
        --languages hindi tamil telugu \
        --train_limit 5000 \
        --val_limit 200 \
        --output_dir runs/exp002

    # Resume:
    python -m streaming_conformer.scripts.train \
        --config runs/exp001/config.yaml \
        --resume step_0005000

Environment:
    HF_TOKEN      — HuggingFace token for gated datasets and IndicBERT-v3
    WANDB_API_KEY — W&B API key (or: wandb login)
"""

import argparse
import logging
import os
import random

import numpy as np
import torch

from streaming_conformer.config.config import TrainingConfig
from streaming_conformer.data.dataset import build_dataloaders
from streaming_conformer.model.asr_model import StreamingASR
from streaming_conformer.tokenizer.tokenizer import IndicTokenizer
from streaming_conformer.training.trainer import Trainer

logger = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",        default=None)
    parser.add_argument("--resume",        default=None,
                        help="Checkpoint tag: 'step_0005000' or 'best'")
    parser.add_argument("--languages",     nargs="+", default=None)
    parser.add_argument("--train_limit",   type=int,  default=None)
    parser.add_argument("--val_limit",     type=int,  default=None)
    parser.add_argument("--output_dir",    default=None)
    parser.add_argument("--wandb_project", default=None)
    parser.add_argument("--no_wandb",      action="store_true")
    parser.add_argument("--wandb_run_id",  default=None,
                        help="W&B run ID to resume logging into (overrides checkpoint meta)")
    parser.add_argument("--debug",         action="store_true",
                        help="Enable verbose step-level debug logging")
    args = parser.parse_args()

    cfg = TrainingConfig.from_yaml(args.config) if args.config else TrainingConfig()

    # ── CLI overrides ─────────────────────────────────────────────────────────
    if args.languages:    cfg.hf_languages = args.languages
    if args.train_limit:  cfg.train_limit  = args.train_limit
    if args.val_limit:    cfg.val_limit    = args.val_limit
    if args.output_dir:   cfg.output_dir   = args.output_dir
    if args.wandb_project: cfg.wandb.project = args.wandb_project
    if args.no_wandb:     cfg.wandb.enabled = False

    # HF token: config → env var
    if not cfg.hf_token:
        cfg.hf_token = os.environ.get("HF_TOKEN")

    cfg.validate()
    set_seed(cfg.seed)

    if args.debug:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)

    # ── Tokenizer: load from IndicBERT-v3 ─────────────────────────────────────
    tokenizer = IndicTokenizer.from_pretrained(
        model_path=cfg.tokenizer.model_path,
    )
    # Sync vocab size into model config
    cfg.model.vocab_size      = tokenizer.vocab_size
    cfg.tokenizer.vocab_size  = tokenizer.vocab_size
    cfg.tokenizer.blank_id    = tokenizer.blank_id

    # ── Model ─────────────────────────────────────────────────────────────────
    model = StreamingASR(
        vocab_size=cfg.model.vocab_size,
        sample_rate=cfg.audio.sample_rate,
        n_mels=cfg.audio.n_mels,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        conv_kernel_size=cfg.model.conv_kernel_size,
        ff_expansion=cfg.model.ff_expansion,
        dropout=cfg.model.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params : {n_params/1e6:.2f}M")
    print(f"Vocab size   : {cfg.model.vocab_size:,}  (IndicBERT-v3 / Gemma-3)")
    print(f"Blank ID     : {tokenizer.blank_id}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(cfg, tokenizer)

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer = Trainer(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        debug=args.debug,
        wandb_run_id=args.wandb_run_id,  # CLI override; None = use checkpoint meta
    )
    trainer.train(resume_tag=args.resume)


if __name__ == "__main__":
    main()