"""
tokenizer.py — AI4Bharat IndicVoices Tamil BPE Tokenizer wrapper.

Uses the official SentencePiece BPE model from:
  github.com/AI4Bharat/IndicVoices/artifacts/tokenizers/ta_256/tokenizer_spe_bpe_v256

Vocab size: 256 tokens (BPE subword units for Tamil)
This is the same tokenizer used in AI4Bharat's own IndicASR models.

WHY 256-token BPE works for CTC (unlike 262k BPE):
  - Small enough that CTC doesn't collapse (model can learn all 256 classes)
  - Better than raw chars — captures Tamil subword units (conjuncts, suffixes)
  - Same approach used by wav2vec2, IndicWav2Vec for Indic ASR

Special token IDs (SentencePiece defaults):
    <unk> = 0
    <s>   = 1  (BOS)
    </s>  = 2  (EOS)
    blank = 0  (we use <unk> as CTC blank — standard practice)

Download tokenizer files first:
    bash streaming_conformer/scripts/download_tokenizer.sh
"""

from __future__ import annotations
import os
from typing import List, Optional


class IndicTokenizer:
    """
    Wrapper around the AI4Bharat IndicVoices SentencePiece BPE tokenizer.
    Drop-in replacement for the previous char-level tokenizer.
    """

    def __init__(self, model_path: str):
        import sentencepiece as spm

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Tokenizer model not found: {model_path}\n"
                f"Run: bash streaming_conformer/scripts/download_tokenizer.sh"
            )

        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)
        self.model_path = model_path

        # Standard SentencePiece special token IDs
        self.unk_id   = self.sp.unk_id()    # 0
        self.bos_id   = self.sp.bos_id()    # 1
        self.eos_id   = self.sp.eos_id()    # 2
        self.pad_id   = self.unk_id         # use <unk> as pad
        self.blank_id = self.unk_id         # CTC blank = <unk> (id=0)

        print(f"Loaded tokenizer: {model_path}")
        print(f"  Vocab size : {self.vocab_size}")
        print(f"  Blank ID   : {self.blank_id}")

    @classmethod
    def from_pretrained(
        cls,
        model_path: str = "tokenizer/ta_256/tokenizer.model",
        # kept for API compatibility — not used
        model_id: Optional[str] = None,
        hf_token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        char_level: bool = False,
        char_vocab_path: Optional[str] = None,
    ) -> "IndicTokenizer":
        """Load from local SentencePiece model file."""
        return cls(model_path)

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()   # 256

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Text → list of BPE token IDs (no BOS/EOS by default for CTC)."""
        ids: List[int] = self.sp.Encode(text, out_type=int)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        """Token IDs → text. Strips blank/pad/bos/eos."""
        skip = {self.blank_id, self.bos_id, self.eos_id}
        ids = [i for i in ids if i not in skip]
        return self.sp.Decode(ids)

    def decode_ctc(self, ids: List[int]) -> str:
        """
        CTC greedy decode:
          1. Collapse consecutive repeated tokens
          2. Remove blank tokens (id=0)
          3. Decode to text
        """
        collapsed, prev = [], None
        for i in ids:
            if i != prev:
                collapsed.append(i)
            prev = i
        tokens = [i for i in collapsed if i != self.blank_id]
        return self.decode(tokens)