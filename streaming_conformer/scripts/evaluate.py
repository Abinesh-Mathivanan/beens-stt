"""
evaluate.py — Load model.pt checkpoint and run greedy CTC decode on samples.

Usage:
    PYTHONPATH=. python streaming_conformer/scripts/evaluate.py \
        --config streaming_conformer/config/default.yaml \
        --checkpoint runs/exp001/checkpoints/best/model.pt \
        --n_samples 5 \
        --language hindi \
        --split train
"""

import argparse
import os
import sys
import torch
from datasets import load_dataset

from streaming_conformer.config.config import TrainingConfig
from streaming_conformer.model.asr_model import StreamingASR


def ctc_decode(pred_ids, blank_id):
    """Collapse repeats then remove blanks."""
    collapsed, prev = [], None
    for idx in pred_ids:
        if idx != prev:
            collapsed.append(idx)
        prev = idx
    return [x for x in collapsed if x != blank_id]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     required=True)
    parser.add_argument("--checkpoint", required=True, help="Path to model.pt")
    parser.add_argument("--n_samples",  type=int, default=5)
    parser.add_argument("--language",   default="hindi")
    parser.add_argument("--split",      default="train")
    args = parser.parse_args()

    cfg = TrainingConfig.from_yaml(args.config)

    # ── Tokenizer ────────────────────────────────────────────────────────────
    print(f"Loading tokenizer: {cfg.tokenizer.model_id}")
    from streaming_conformer.tokenizer.tokenizer import IndicTokenizer as _IndicTok
    tok = _IndicTok.from_pretrained(
        model_path=cfg.tokenizer.model_path,
    )
    blank_id = tok.blank_id
    print(f"  Vocab size : {tok.vocab_size}")
    print(f"  Blank ID   : {blank_id}")
    print(f"  Mode       : {'char-level' if cfg.tokenizer.char_level else 'bpe'}")

    # ── Model ────────────────────────────────────────────────────────────────
    print(f"\nBuilding model (d={cfg.model.d_model}, L={cfg.model.n_layers})...")
    model = StreamingASR(
        vocab_size=tok.vocab_size,
        n_mels=cfg.audio.n_mels,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        n_layers=cfg.model.n_layers,
        conv_kernel_size=cfg.model.conv_kernel_size,
        dropout=0.0,
    )

    print(f"Loading checkpoint: {args.checkpoint}")
    if args.checkpoint.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
        except ImportError:
            raise ImportError(
                "The safetensors package is required to load this model. "
                "Please run `pip install safetensors`."
            )
        state = load_file(args.checkpoint, device="cpu")
    else:
        state = torch.load(args.checkpoint, map_location="cpu")
        
    model.load_state_dict(state)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters : {n_params/1e6:.2f}M")

    # ── Dataset ──────────────────────────────────────────────────────────────
    print(f"\nLoading {args.language}/{args.split} (streaming)...")
    ds = load_dataset(
        "ai4bharat/IndicVoices",
        args.language,
        split=args.split,
        token=cfg.hf_token or os.environ.get("HF_TOKEN"),
        streaming=True,
    )

    # ── Inference ─────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Greedy CTC decode — {args.n_samples} samples")
    print(f"{'='*60}\n")

    collected = 0
    with torch.no_grad():
        for item in ds:
            if collected >= args.n_samples:
                break

            transcript = (
                item.get("normalized") or
                item.get("verbatim") or
                item.get("text") or ""
            ).strip()
            if not transcript:
                continue

            # Decode audio
            audio_obj = item["audio_filepath"]
            frame_batch = audio_obj.get_all_samples()
            wav = frame_batch.data.squeeze().float()   # (N,) or (C, N)
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)                 # (1, N)
            elif wav.dim() == 2 and wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)

            sr = int(frame_batch.sample_rate)
            if sr != cfg.audio.sample_rate:
                import torchaudio
                wav = torchaudio.functional.resample(wav, sr, cfg.audio.sample_rate)

            # Forward
            log_probs, _ = model(wav)                  # (1, T, V)
            pred_ids = log_probs.argmax(dim=-1)[0].tolist()

            # CTC decode
            tokens = ctc_decode(pred_ids, blank_id)
            hyp = tok.decode(tokens).strip()

            # Stats
            n_unique    = len(set(pred_ids))
            blank_frac  = pred_ids.count(blank_id) / max(len(pred_ids), 1)
            enc_len     = len(pred_ids)
            tok_len     = len(tok.encode(transcript))

            print(f"Sample {collected + 1}")
            print(f"  REF        : {transcript}")
            print(f"  HYP        : {hyp if hyp else '[BLANK/EMPTY]'}")
            print(f"  enc_len    : {enc_len}  tok_len: {tok_len}")
            print(f"  unique_ids : {n_unique}  blank_frac: {blank_frac:.2%}")
            print(f"  raw_ids    : {pred_ids[:20]}")
            print()

            collected += 1


if __name__ == "__main__":
    main()