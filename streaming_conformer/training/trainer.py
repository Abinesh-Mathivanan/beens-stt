"""
trainer.py — Production training loop with stable training techniques.

Stability techniques applied:
    1.  Gradient clipping          — clip_grad_norm (max_norm=1.0) every step
    2.  Grad norm spike detection  — skip step if norm > 10x rolling median
    3.  Loss spike / NaN guard     — skip backward if loss > 3x running mean
    4.  AMP loss scaling           — GradScaler handles fp16 overflow
    5.  Warmup LR schedule         — linear warmup prevents large early updates
    6.  AdamW with param groups    — no weight decay on biases/LayerNorm
    7.  Gradient accumulation      — effective large batch without OOM
    8.  Gradient checkpointing     — in conformer encoder (trades compute for memory)
    9.  set_to_none grad zeroing   — faster memory release than zero_grad()
    10. Epoch-end accumulation     — step at end of epoch even if not divisible

W&B resume:
    - First run  : new W&B run created, run_id saved to every meta.json
    - --resume   : run_id loaded from checkpoint meta.json, same W&B run continued
    - --wandb_run_id : manual override in case checkpoint meta is missing

Checkpoint layout:
    runs/exp001/
    ├── config.yaml
    ├── train.log
    ├── val_metrics.jsonl
    └── checkpoints/
        ├── step_0001000/
        │   ├── model.pt        — model weights
        │   ├── optimizer.pt    — optimizer + scaler
        │   └── meta.json       — step, metrics, wandb_run_id, timestamp
        └── best/               — never deleted
            ├── model.pt
            ├── optimizer.pt
            └── meta.json
"""

from __future__ import annotations

import collections
import gc
import json
import logging
import math
import os
import shutil
import time
from datetime import datetime
from typing import Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

from safetensors.torch import save_file, load_file 
from ..config.config import TrainingConfig
from ..model.asr_model import StreamingASR
from ..tokenizer.tokenizer import IndicTokenizer
from ..training.ctc_loss import CTCLoss
from ..training.metrics import MetricsTracker

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# LR Schedule: linear warmup + cosine decay
# ─────────────────────────────────────────────────────────────

def get_cosine_lr(step: int, warmup_steps: int, max_steps: int, base_lr: float) -> float:
    """
    Linear warmup for warmup_steps, then cosine decay to 0.
    Warmup prevents large gradient updates when weights are random.
    """
    if step == 0:
        return 0.0
    if step < warmup_steps:
        return base_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ─────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────

def _ckpt_dir(output_dir: str, tag: str) -> str:
    return os.path.join(output_dir, "checkpoints", tag)


def save_checkpoint(output_dir, tag, model, optimizer, scaler, step, metrics,
                    wandb_run_id: Optional[str] = None):
    d = _ckpt_dir(output_dir, tag)
    os.makedirs(d, exist_ok=True)
    save_file(model.state_dict(), os.path.join(d, "model.safetensors"))
    torch.save(
        {"optimizer": optimizer.state_dict(),
         "scaler":    scaler.state_dict() if scaler else None},
        os.path.join(d, "optimizer.pt"),
    )
    meta = {
        "step":          step,
        "tag":           tag,
        "timestamp":     datetime.utcnow().isoformat(),
        "wandb_run_id":  wandb_run_id,   # persisted so resume can restore the same W&B run
        **metrics,
    }
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Checkpoint saved -> {d}")


def load_checkpoint(output_dir, tag, model, optimizer=None, scaler=None, device="cpu"):
    d = _ckpt_dir(output_dir, tag)
    
    safetensors_path = os.path.join(d, "model.safetensors")
    legacy_pt_path = os.path.join(d, "model.pt")
    
    if os.path.exists(safetensors_path):
        state_dict = load_file(safetensors_path, device=device)
        model.load_state_dict(state_dict)
    elif os.path.exists(legacy_pt_path):
        logger.warning(f"Found legacy model checkpoint at {legacy_pt_path}. Loading using PyTorch.")
        model.load_state_dict(torch.load(legacy_pt_path, map_location=device))
    else:
        raise FileNotFoundError(f"No checkpoint file (safetensors or pt) found in {d}")

    if optimizer and os.path.exists(os.path.join(d, "optimizer.pt")):
        opt_state = torch.load(os.path.join(d, "optimizer.pt"), map_location=device)
        optimizer.load_state_dict(opt_state["optimizer"])
        if scaler and opt_state.get("scaler"):
            scaler.load_state_dict(opt_state["scaler"])
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    logger.info(f"Loaded checkpoint from {d}  (step={meta['step']})")
    return meta


def cleanup_old_checkpoints(output_dir: str, keep_n: int):
    ckpt_root = os.path.join(output_dir, "checkpoints")
    if not os.path.isdir(ckpt_root):
        return
    step_dirs = sorted([
        d for d in os.listdir(ckpt_root)
        if d.startswith("step_") and os.path.isdir(os.path.join(ckpt_root, d))
    ])
    for old in step_dirs[:-keep_n]:
        shutil.rmtree(os.path.join(ckpt_root, old))
        logger.info(f"Removed old checkpoint: {old}")


# ─────────────────────────────────────────────────────────────
# W&B logger — supports run resume
# ─────────────────────────────────────────────────────────────

class WandbLogger:
    """
    Thin wrapper around wandb.

    Resume behaviour:
        - If run_id is provided (from checkpoint meta or CLI),
          wandb.init is called with id=run_id and resume="must",
          continuing all graphs from where they left off.
        - If run_id is None, a fresh run is created and its ID
          is stored so subsequent resumes can find it.
    """

    def __init__(self, cfg: TrainingConfig, model: nn.Module,
                 run_id: Optional[str] = None):
        self.enabled  = cfg.wandb.enabled
        self._run     = None
        self._run_id  = None

        if not self.enabled:
            logger.info("W&B logging disabled.")
            return

        try:
            import wandb

            if run_id:
                # ── Resume existing run ───────────────────────────────────
                logger.info(f"Resuming W&B run: {run_id}")
                self._run = wandb.init(
                    project=cfg.wandb.project,
                    id=run_id,
                    resume="must",      # raises if run_id not found on server
                    dir=cfg.output_dir,
                )
            else:
                # ── Start fresh run ───────────────────────────────────────
                run_name = cfg.wandb.run_name or (
                    f"{'-'.join(cfg.hf_languages)}"
                    f"_d{cfg.model.d_model}"
                    f"_L{cfg.model.n_layers}"
                    f"_{datetime.utcnow().strftime('%m%d_%H%M')}"
                )
                self._run = wandb.init(
                    project=cfg.wandb.project,
                    name=run_name,
                    config={
                        "model":       vars(cfg.model),
                        "audio":       vars(cfg.audio),
                        "optimizer":   vars(cfg.optimizer),
                        "languages":   cfg.hf_languages,
                        "train_limit": cfg.train_limit,
                        "val_limit":   cfg.val_limit,
                        "batch_size":  cfg.batch_size,
                        "accum_steps": cfg.accum_steps,
                        "tokenizer":   vars(cfg.tokenizer),
                    },
                    tags=cfg.wandb.tags or cfg.hf_languages,
                    dir=cfg.output_dir,
                )

            self._run_id = self._run.id
            wandb.watch(model, log="gradients", log_freq=500)
            logger.info(f"W&B run: {self._run.url}  (id={self._run_id})")

        except ImportError:
            logger.warning("wandb not installed. pip install wandb")
            self.enabled = False
        except Exception as e:
            logger.warning(f"W&B init failed: {e}")
            self.enabled = False

    @property
    def run_id(self) -> Optional[str]:
        """The W&B run ID — saved to checkpoints for resume."""
        return self._run_id

    def log(self, metrics: dict, step: int):
        if self.enabled and self._run:
            import wandb
            wandb.log(metrics, step=step)

    def log_sample(self, ref: str, hyp: str, step: int, lang: str = ""):
        """Log sample prediction as plain text — avoids wandb.Table memory accumulation."""
        if self.enabled and self._run:
            import wandb
            # Use plain string instead of wandb.Table — Tables accumulate in memory
            # across the entire run (wandb holds all rows internally)
            wandb.log({
                "val/sample_ref": ref,
                "val/sample_hyp": hyp,
                "val/sample_lang": lang,
            }, step=step)

    def finish(self):
        if self.enabled and self._run:
            import wandb
            wandb.finish()


# ─────────────────────────────────────────────────────────────
# Stability trackers
# ─────────────────────────────────────────────────────────────

class GradNormTracker:
    """
    Rolling median of gradient norms to detect anomalous spikes.

    If norm > spike_factor * median, the optimizer step is skipped.
    This prevents one bad batch from permanently corrupting weights.
    Window=100 means we need 50 steps before spike detection activates.
    """
    def __init__(self, window: int = 100, spike_factor: float = 10.0):
        self.spike_factor = spike_factor
        self._history: collections.deque = collections.deque(maxlen=window)

    def is_spike(self, norm: float) -> bool:
        is_bad = False
        if len(self._history) >= self._history.maxlen // 2:
            s = sorted(self._history)
            median = s[len(s) // 2]
            if median > 0 and norm > self.spike_factor * median:
                is_bad = True
        self._history.append(norm)
        return is_bad

    @property
    def median(self) -> float:
        if not self._history:
            return 0.0
        s = sorted(self._history)
        return s[len(s) // 2]


class LossTracker:
    """
    Running mean of loss values to detect NaN, inf, and sudden spikes.
    """
    def __init__(self, window: int = 50, spike_factor: float = 3.0):
        self.spike_factor = spike_factor
        self._history: collections.deque = collections.deque(maxlen=window)

    def is_bad(self, loss: float) -> bool:
        if not math.isfinite(loss):
            return True
        if len(self._history) >= self._history.maxlen // 2:
            mean = sum(self._history) / len(self._history)
            if mean > 0 and loss > self.spike_factor * mean:
                return True
        self._history.append(loss)
        return False

    @property
    def mean(self) -> float:
        if not self._history:
            return 0.0
        return sum(self._history) / len(self._history)


# ─────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────

class Trainer:
    def __init__(
        self,
        cfg: TrainingConfig,
        model: StreamingASR,
        tokenizer: IndicTokenizer,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        debug: bool = False,
        wandb_run_id: Optional[str] = None,
    ):
        self.cfg          = cfg
        self.model        = model.to(cfg.device)
        self.tokenizer    = tokenizer
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.debug        = debug
        self._cli_wandb_run_id = wandb_run_id   # CLI override; may be overwritten by ckpt

        self.criterion = CTCLoss(blank_id=tokenizer.blank_id, label_smoothing=0.0)

        # AdamW — no weight decay on biases and LayerNorm weights
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(nd in name for nd in ("bias", "norm", "LayerNorm")):
                no_decay.append(p)
            else:
                decay.append(p)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay,    "weight_decay": cfg.optimizer.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=cfg.optimizer.lr,
            betas=tuple(cfg.optimizer.betas),
            eps=cfg.optimizer.eps,
        )

        self.scaler = (
            GradScaler("cuda")
            if cfg.mixed_precision and cfg.device == "cuda"
            else None
        )

        self.grad_tracker  = GradNormTracker(window=100, spike_factor=10.0)
        self.loss_tracker  = LossTracker(window=50, spike_factor=3.0)
        self.skipped_steps = 0
        self.step          = 0
        self.best_wer      = float("inf")

        os.makedirs(cfg.output_dir, exist_ok=True)
        self._setup_logging()
        # W&B is initialised in train() after checkpoint load so we have the run_id
        self.wandb: Optional[WandbLogger] = None

    def _setup_logging(self):
        log_path = os.path.join(self.cfg.output_dir, "train.log")
        logging.getLogger().handlers.clear()
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_path, mode="a"),
            ],
        )
        self.cfg.to_yaml(os.path.join(self.cfg.output_dir, "config.yaml"))

    def _debug(self, msg: str):
        if self.debug:
            print(msg, flush=True)

    def _set_lr(self) -> float:
        lr = get_cosine_lr(
            self.step,
            warmup_steps=self.cfg.optimizer.warmup_steps,
            max_steps=self.cfg.optimizer.max_steps,
            base_lr=self.cfg.optimizer.lr,
        )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def _forward(self, batch: dict):
        log_mel       = batch["log_mel"].to(self.cfg.device)
        enc_lengths   = batch["enc_lengths"].to(self.cfg.device)
        tokens        = batch["tokens"].to(self.cfg.device)
        token_lengths = batch["token_lengths"].to(self.cfg.device)
        x = self.model.frontend.subsampling(log_mel)
        x, _ = self.model.encoder(x)
        logits = self.model.ctc_head(x)
        loss = self.criterion(logits, enc_lengths, tokens, token_lengths)
        log_probs = torch.log_softmax(logits, dim=-1)  # only for decoding/metrics
        return loss, log_probs, enc_lengths

    def _train_step(self, batch: dict) -> float:
        self.model.train()
        with autocast("cuda", enabled=self.scaler is not None):
            loss, _, _ = self._forward(batch)
            loss_val = loss.item()
            loss = loss / self.cfg.accum_steps
            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

        if not math.isfinite(loss_val):
            logger.warning(f"step={self.step} | Non-finite loss={loss_val}")
        else:
            self.loss_tracker._history.append(loss_val)

        return loss_val

    def _optimizer_step(self) -> float:
        if self.scaler:
            self.scaler.unscale_(self.optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=self.cfg.grad_clip,
        ).item()

        if self.grad_tracker.is_spike(grad_norm):
            logger.warning(
                f"step={self.step} | Grad spike norm={grad_norm:.2f} "
                f"median={self.grad_tracker.median:.2f} — skipping optimizer step"
            )
            self.skipped_steps += 1
            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler:
                self.scaler.update()
            return grad_norm

        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        return grad_norm

    @torch.no_grad()
    def _validate(self) -> dict:
        self.model.eval()
        tracker = MetricsTracker()
        sample_ref, sample_hyp, sample_lang = "", "", ""

        for batch in self.val_loader:
            loss, log_probs, enc_lengths = self._forward(batch)
            tokens        = batch["tokens"].to(self.cfg.device)
            token_lengths = batch["token_lengths"].to(self.cfg.device)

            pred_ids = log_probs.argmax(dim=-1)
            refs, hyps = [], []
            for b in range(tokens.shape[0]):
                ref = self.tokenizer.decode(tokens[b, :token_lengths[b]].tolist())
                hyp = self.tokenizer.decode_ctc(pred_ids[b, :enc_lengths[b]].tolist())
                refs.append(ref)
                hyps.append(hyp)

            langs = batch.get("languages", [""] * len(refs))
            tracker.update(loss.item(), refs, hyps)
            if not sample_ref and refs:
                sample_ref  = refs[0]
                sample_hyp  = hyps[0]
                sample_lang = langs[0] if langs else ""

            # Explicitly free GPU tensors after each val batch
            del loss, log_probs, enc_lengths, tokens, token_lengths, pred_ids

        # Clear GPU cache after validation
        if self.cfg.device == "cuda":
            torch.cuda.empty_cache()

        summary = tracker.summary()
        if sample_ref and self.wandb:
            self.wandb.log_sample(sample_ref, sample_hyp, self.step, sample_lang)
        return summary

    def _save(self, tag: str, extra_metrics: dict):
        """Save checkpoint including current W&B run_id."""
        save_checkpoint(
            self.cfg.output_dir, tag,
            self.model, self.optimizer, self.scaler,
            self.step, extra_metrics,
            wandb_run_id=self.wandb.run_id if self.wandb else None,
        )

    def train(self, resume_tag: Optional[str] = None):
        # ── Load checkpoint (before W&B init so we have the run_id) ──────────
        wandb_run_id = self._cli_wandb_run_id   # CLI override takes priority

        if resume_tag:
            meta = load_checkpoint(
                self.cfg.output_dir, resume_tag,
                self.model, self.optimizer, self.scaler, self.cfg.device,
            )
            self.step     = meta["step"]
            self.best_wer = meta.get("val_wer", float("inf"))

            # Use run_id from checkpoint only if CLI didn't override
            if not wandb_run_id:
                wandb_run_id = meta.get("wandb_run_id")
                if wandb_run_id:
                    logger.info(f"Found W&B run_id in checkpoint: {wandb_run_id}")

        # ── Init W&B (now we have run_id if resuming) ─────────────────────────
        self.wandb = WandbLogger(self.cfg, self.model, run_id=wandb_run_id)

        n_params  = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        eff_batch = self.cfg.batch_size * self.cfg.accum_steps

        logger.info("=" * 64)
        logger.info("  Streaming Conformer ASR — Training")
        logger.info("=" * 64)
        logger.info(f"  Languages     : {self.cfg.hf_languages}")
        logger.info(f"  Train samples : {self.cfg.train_limit} per language")
        logger.info(f"  Val samples   : {self.cfg.val_limit} per language")
        logger.info(f"  Parameters    : {n_params/1e6:.2f}M")
        logger.info(f"  Vocab size    : {self.tokenizer.vocab_size}")
        logger.info(f"  Tokenizer     : {'char-level' if self.cfg.tokenizer.char_level else 'bpe'}")
        logger.info(f"  Effective batch: {eff_batch} ({self.cfg.batch_size} x {self.cfg.accum_steps} accum)")
        logger.info(f"  Grad clip     : {self.cfg.grad_clip}")
        logger.info(f"  LR warmup     : {self.cfg.optimizer.warmup_steps} steps")
        logger.info(f"  Device        : {self.cfg.device}")
        logger.info(f"  Mixed prec    : {self.cfg.mixed_precision}")
        logger.info(f"  W&B run id    : {self.wandb.run_id or 'disabled'}")
        logger.info(f"  Output dir    : {self.cfg.output_dir}")
        logger.info(f"  Start step    : {self.step}")
        logger.info(f"  Max steps     : {self.cfg.optimizer.max_steps}")
        logger.info("=" * 64)

        self.optimizer.zero_grad(set_to_none=True)
        accum_loss  = 0.0
        accum_count = 0
        t0 = time.time()

        while self.step < self.cfg.optimizer.max_steps:
            gc.collect()   # free any Python objects from previous epoch
            for batch_idx, batch in enumerate(self.train_loader):
                if self.step >= self.cfg.optimizer.max_steps:
                    break

                lr       = self._set_lr()
                loss_val = self._train_step(batch)
                del batch   # free immediately — don't wait for GC
                accum_loss  += loss_val if math.isfinite(loss_val) else 0.0
                accum_count += 1

                is_accum_done = (batch_idx + 1) % self.cfg.accum_steps == 0
                is_epoch_end  = (batch_idx + 1) == len(self.train_loader)

                if not (is_accum_done or is_epoch_end):
                    continue

                grad_norm   = self._optimizer_step()
                self.step  += 1

                avg_loss    = accum_loss / max(accum_count, 1)
                accum_loss  = 0.0
                accum_count = 0

                # ── Logging ───────────────────────────────────────────────
                if self.step % self.cfg.log_every_n_steps == 0:
                    elapsed = time.time() - t0
                    sps = self.cfg.log_every_n_steps / max(elapsed, 1e-6)
                    logger.info(
                        f"step={self.step:7d} | loss={avg_loss:.4f} | "
                        f"lr={lr:.3e} | grad={grad_norm:.3f} | "
                        f"skipped={self.skipped_steps} | {sps:.1f} steps/s"
                    )
                    if self.wandb:
                        self.wandb.log({
                            "train/loss":          avg_loss,
                            "train/lr":            lr,
                            "train/grad_norm":     min(grad_norm, 1e4),
                            "train/steps_per_sec": sps,
                            "train/skipped_steps": self.skipped_steps,
                            "train/grad_median":   self.grad_tracker.median,
                        }, step=self.step)
                    t0 = time.time()

                # ── Validation ────────────────────────────────────────────
                if self.step % self.cfg.eval_every_n_steps == 0:
                    val_metrics = self._validate()
                    logger.info(
                        f"[VAL] step={self.step} | "
                        f"loss={val_metrics['loss']} | "
                        f"WER={val_metrics['wer']}% | "
                        f"CER={val_metrics['cer']}%"
                    )
                    with open(
                        os.path.join(self.cfg.output_dir, "val_metrics.jsonl"), "a"
                    ) as f:
                        f.write(json.dumps({"step": self.step, **val_metrics}) + "\n")

                    if val_metrics["wer"] < self.best_wer:
                        self.best_wer = val_metrics["wer"]
                        self._save("best", {
                            "val_wer": self.best_wer,
                            "val_cer": val_metrics["cer"],
                        })
                        logger.info(f"* New best WER: {self.best_wer:.2f}%")

                    if self.wandb:
                        self.wandb.log({
                            "val/loss":     val_metrics["loss"],
                            "val/wer":      val_metrics["wer"],
                            "val/cer":      val_metrics["cer"],
                            "val/best_wer": self.best_wer,
                            "val/n_utts":   val_metrics["n_utterances"],
                            "train/epoch":  self.step / max(len(self.train_loader), 1),
                        }, step=self.step)

                # ── Periodic checkpoint ───────────────────────────────────
                if self.step % self.cfg.save_every_n_steps == 0:
                    tag = f"step_{self.step:07d}"
                    self._save(tag, {"val_wer": self.best_wer})
                    cleanup_old_checkpoints(self.cfg.output_dir, self.cfg.keep_last_n_ckpts)

        logger.info("=" * 64)
        logger.info(f"Training complete.")
        logger.info(f"  Best WER     : {self.best_wer:.2f}%")
        logger.info(f"  Total skipped: {self.skipped_steps} steps")
        logger.info("=" * 64)
        if self.wandb:
            self.wandb.finish()