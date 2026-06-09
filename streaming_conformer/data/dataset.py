"""
dataset.py — IndicVoices HuggingFace Dataset loader.

Loads the full dataset locally and converts audio arrays to int16 to reduce RAM.
num_workers=0 because keeping data in a single thread avoids any multi-processing
overhead and Copy-on-Write RAM bloat.
"""

from __future__ import annotations

import gc  # Fixed: Imported gc globally to prevent NameError
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset, ConcatDataset

from ..config.config import TrainingConfig
from ..data.augment import SpecAugment
from ..model.frontend import MelFrontend
from ..tokenizer.tokenizer import IndicTokenizer

logger = logging.getLogger(__name__)

INDICVOICES_LANGUAGES = [
    "assamese", "bengali", "bodo", "dogri", "gujarati", "hindi",
    "kannada", "kashmiri", "konkani", "maithili", "malayalam",
    "manipuri", "marathi", "nepali", "odia", "punjabi", "sanskrit",
    "santali", "sindhi", "tamil", "telugu", "urdu",
]


def _decode_audio(audio_obj) -> Tuple[np.ndarray, int]:
    """
    Decode audio from datasets.features._torchcodec.AudioDecoder.
    Confirmed attrs: get_all_samples, get_samples_played_in_range,
                     metadata, stream_index
    """
    class_name = type(audio_obj).__name__

    if class_name == "AudioDecoder":
        frame_batch = audio_obj.get_all_samples()
        array = frame_batch.data.squeeze().numpy()
        sr    = int(frame_batch.sample_rate)
        return array, sr

    if isinstance(audio_obj, dict):
        return np.asarray(audio_obj["array"], dtype=np.float32), int(audio_obj["sampling_rate"])

    if isinstance(audio_obj, (str, os.PathLike)):
        waveform, sr = torchaudio.load(str(audio_obj))
        return waveform.numpy().squeeze(), sr

    if hasattr(audio_obj, "array") and hasattr(audio_obj, "sampling_rate"):
        return np.asarray(audio_obj.array, dtype=np.float32), int(audio_obj.sampling_rate)

    raise ValueError(
        f"Cannot decode audio. type={type(audio_obj)} "
        f"attrs={[a for a in dir(audio_obj) if not a.startswith('_')]}"
    )


class IndicVoicesDataset(Dataset):
    """
    Loads IndicVoices and caches them as space-efficient int16 arrays.

    Pre-fetches `limit` samples into self.samples during __init__,
    converting them to int16 to preserve RAM.
    """

    def __init__(
        self,
        language: str,
        split: str,
        tokenizer: IndicTokenizer,
        cfg: TrainingConfig,
        training: bool = True,
        limit: Optional[int] = None,
        hf_token: Optional[str] = None,
    ):
        self.language = language
        self.split = split
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.training = training
        self.limit = limit

        token = hf_token or os.environ.get("HF_TOKEN")

        self.mel_frontend = MelFrontend(
            sample_rate=cfg.audio.sample_rate,
            n_mels=cfg.audio.n_mels,
            n_fft=cfg.audio.n_fft,
            hop_length=cfg.audio.hop_length,
            win_length=cfg.audio.win_length,
            f_min=cfg.audio.f_min,
            f_max=cfg.audio.f_max,
        )

        if training and cfg.spec_aug.enabled:
            self.augment = SpecAugment(
                freq_mask_param=cfg.spec_aug.freq_mask_param,
                time_mask_param=cfg.spec_aug.time_mask_param,
                n_freq_masks=cfg.spec_aug.n_freq_masks,
                n_time_masks=cfg.spec_aug.n_time_masks,
                time_mask_ratio=cfg.spec_aug.time_mask_ratio,
            )
        else:
            self.augment = None

        logger.info(
            f"[{language}/{split}] Pre-fetching and compressing "
            f"{'up to ' + str(limit) if limit else 'all'} samples to int16..."
        )
        self.samples = self._stream_and_collect(token)
        logger.info(f"[{language}/{split}] Ready — {len(self.samples)} samples loaded.")

    def _stream_and_collect(self, token: Optional[str]) -> List[Dict]:
        """
        Stream from HF and decode/resample audio immediately into numpy int16 arrays.
        """
        from datasets import load_dataset

        hf_dataset = load_dataset(
            "ai4bharat/IndicVoices",
            self.language,
            split=self.split,
            token=token,
            streaming=False,
            verification_mode="no_checks",
        )

        samples = []
        skipped_duration = 0
        skipped_empty    = 0
        skipped_error    = 0
        first_error_detail_logged = False

        iterated = 0
        for item in hf_dataset:
            iterated += 1

            if (iterated % 500 == 0 or iterated == 1) and logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"  [{self.language}/{self.split}] "
                    f"iterated={iterated} collected={len(samples)} "
                    f"skipped_dur={skipped_duration} empty={skipped_empty} err={skipped_error}"
                )

            if self.limit and len(samples) >= self.limit:
                break

            transcript = (
                item.get("normalized") or
                item.get("verbatim") or
                item.get("text") or
                ""
            ).strip()

            if not transcript:
                skipped_empty += 1
                continue

            duration = float(item.get("duration", 0.0))
            if duration > self.cfg.audio.max_duration_sec or duration < self.cfg.audio.min_duration_sec:
                skipped_duration += 1
                continue

            try:
                array, sr = _decode_audio(item["audio_filepath"])

                if sr != self.cfg.audio.sample_rate:
                    waveform = torch.from_numpy(array)
                    if waveform.dim() == 1:
                        waveform = waveform.unsqueeze(0)
                    elif waveform.dim() == 2 and waveform.shape[0] > 1:
                        waveform = waveform.mean(dim=0, keepdim=True)

                    waveform = torchaudio.functional.resample(
                        waveform, sr, self.cfg.audio.sample_rate
                    )
                    array = waveform.squeeze(0).numpy()
                    sr = self.cfg.audio.sample_rate

            except Exception as e:
                skipped_error += 1
                if not first_error_detail_logged:
                    audio_obj = item.get("audio_filepath")
                    logger.warning(
                        f"Audio decode/resample error (first): type={type(audio_obj)} error={e}"
                    )
                    first_error_detail_logged = True
                continue

            # Safely compress the float32 dynamic range to a 16-bit integer space
            array_int16 = (array * 32767.0).clip(-32768, 32767).astype(np.int16)

            samples.append({
                "array":      array_int16,  # Takes 2 bytes instead of 4
                "sr":         int(sr),
                "transcript": transcript,
                "language":   self.language,
                "duration":   duration,
            })

        logger.info(
            f"  [{self.language}/{self.split}] Done. "
            f"Collected={len(samples)}, "
            f"skipped_dur={skipped_duration}, "
            f"skipped_empty={skipped_empty}, "
            f"skipped_err={skipped_error}"
        )

        del hf_dataset
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        item = self.samples[idx]

        # Decompress back to float32 on the fly
        waveform = torch.from_numpy(item["array"]).float() / 32767.0

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        log_mel = self.mel_frontend(waveform).squeeze(0)    # (F, T)

        if self.augment is not None:
            log_mel = self.augment(log_mel.unsqueeze(0)).squeeze(0)

        token_ids = self.tokenizer.encode(item["transcript"])
        token_ids = torch.tensor(token_ids, dtype=torch.long)

        return {
            "log_mel":    log_mel,
            "token_ids":  token_ids,
            "mel_len":    log_mel.shape[1],
            "token_len":  len(token_ids),
            "language":   item["language"],
            "transcript": item["transcript"],
        }


def build_dataloaders(
    cfg: TrainingConfig,
    tokenizer: IndicTokenizer,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    from .collator import IndicCollator

    hf_token    = getattr(cfg, "hf_token", None) or os.environ.get("HF_TOKEN")
    languages   = cfg.hf_languages
    train_limit = cfg.train_limit
    val_limit   = cfg.val_limit

    train_datasets, val_datasets = [], []

    for lang in languages:
        train_datasets.append(IndicVoicesDataset(
            language=lang, split="train",
            tokenizer=tokenizer, cfg=cfg,
            training=True, limit=train_limit,
            hf_token=hf_token,
        ))
        val_datasets.append(IndicVoicesDataset(
            language=lang, split="valid",
            tokenizer=tokenizer, cfg=cfg,
            training=False, limit=val_limit,
            hf_token=hf_token,
        ))

    train_dataset = ConcatDataset(train_datasets)
    val_dataset   = ConcatDataset(val_datasets)

    logger.info(f"Total train samples : {len(train_dataset)}")
    logger.info(f"Total val samples   : {len(val_dataset)}")

    collator = IndicCollator(pad_id=tokenizer.pad_id)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collator,
        pin_memory=False,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=False,
        drop_last=False,
    )

    return train_loader, val_loader