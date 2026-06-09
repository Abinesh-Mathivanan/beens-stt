"""
metrics.py — Production-grade WER / CER for ASR (Indic-safe).

Improvements:
    - Unicode normalization (NFC)
    - Case folding + punctuation removal
    - Grapheme-aware CER (correct for Indic scripts)
    - Robust to empty / degenerate hypotheses
    - Corpus-level aggregation (stable metrics)

Requires:
    pip install regex
"""

from __future__ import annotations
from typing import List
import unicodedata
import regex as re


# ─────────────────────────────────────────────────────────────
# Normalization
# ─────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """Unicode + punctuation + whitespace normalization."""
    text = unicodedata.normalize("NFC", text)
    text = text.lower()

    # Remove punctuation (keeps letters/numbers across scripts)
    text = re.sub(r"[^\p{L}\p{N}\s]", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_graphemes(text: str) -> List[str]:
    """Split into Unicode grapheme clusters (NOT codepoints)."""
    return re.findall(r"\X", text)


# ─────────────────────────────────────────────────────────────
# Edit distance
# ─────────────────────────────────────────────────────────────

def _edit_distance(ref: List, hyp: List) -> int:
    """Levenshtein distance (optimized DP, O(min(R,H)) memory)."""
    R, H = len(ref), len(hyp)

    if R == 0:
        return H
    if H == 0:
        return R

    dp = list(range(H + 1))

    for i in range(1, R + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, H + 1):
            cur = dp[j]
            if ref[i - 1] == hyp[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(dp[j], dp[j - 1], prev)
            prev = cur

    return dp[H]


# ─────────────────────────────────────────────────────────────
# Public metrics
# ─────────────────────────────────────────────────────────────

def compute_wer(references: List[str], hypotheses: List[str]) -> float:
    total_errors = 0
    total_words = 0

    for ref, hyp in zip(references, hypotheses):
        ref = normalize(ref)
        hyp = normalize(hyp)

        ref_words = ref.split()
        hyp_words = hyp.split()

        # Handle empty reference safely
        if len(ref_words) == 0:
            continue

        total_errors += _edit_distance(ref_words, hyp_words)
        total_words += len(ref_words)

    return total_errors / max(total_words, 1)


def compute_cer(references: List[str], hypotheses: List[str]) -> float:
    total_errors = 0
    total_chars = 0

    for ref, hyp in zip(references, hypotheses):
        ref = normalize(ref)
        hyp = normalize(hyp)

        ref_chars = split_graphemes(ref.replace(" ", ""))
        hyp_chars = split_graphemes(hyp.replace(" ", ""))

        if len(ref_chars) == 0:
            continue

        total_errors += _edit_distance(ref_chars, hyp_chars)
        total_chars += len(ref_chars)

    return total_errors / max(total_chars, 1)


# ─────────────────────────────────────────────────────────────
# Metrics tracker
# ─────────────────────────────────────────────────────────────

class MetricsTracker:
    """Robust streaming aggregation of loss / WER / CER."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_loss = 0.0
        self.total_wer_errors = 0
        self.total_wer_ref = 0
        self.total_cer_errors = 0
        self.total_cer_ref = 0
        self.n_batches = 0
        self.n_utterances = 0

    def update(
        self,
        loss: float,
        references: List[str],
        hypotheses: List[str],
    ):
        self.total_loss += float(loss)
        self.n_batches += 1
        self.n_utterances += len(references)

        for ref, hyp in zip(references, hypotheses):
            ref_n = normalize(ref)
            hyp_n = normalize(hyp)

            # ── WER ────────────────────────────────────────────
            ref_w = ref_n.split()
            hyp_w = hyp_n.split()

            if len(ref_w) > 0:
                self.total_wer_errors += _edit_distance(ref_w, hyp_w)
                self.total_wer_ref += len(ref_w)

            # ── CER (grapheme-aware) ──────────────────────────
            ref_c = split_graphemes(ref_n.replace(" ", ""))
            hyp_c = split_graphemes(hyp_n.replace(" ", ""))

            if len(ref_c) > 0:
                self.total_cer_errors += _edit_distance(ref_c, hyp_c)
                self.total_cer_ref += len(ref_c)

    @property
    def avg_loss(self) -> float:
        return self.total_loss / max(self.n_batches, 1)

    @property
    def wer(self) -> float:
        return self.total_wer_errors / max(self.total_wer_ref, 1)

    @property
    def cer(self) -> float:
        return self.total_cer_errors / max(self.total_cer_ref, 1)

    def summary(self) -> dict:
        return {
            "loss": round(self.avg_loss, 4),
            "wer":  round(self.wer * 100, 2),
            "cer":  round(self.cer * 100, 2),
            "n_utterances": self.n_utterances,
        }