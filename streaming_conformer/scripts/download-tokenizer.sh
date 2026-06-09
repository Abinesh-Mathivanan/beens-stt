#!/bin/bash
# Download the official AI4Bharat Tamil tokenizer (vocab=256, BPE SentencePiece)
# from the IndicVoices GitHub repo

mkdir -p tokenizer/hi_256

BASE="https://raw.githubusercontent.com/AI4Bharat/IndicVoices/master/artifacts/tokenizers/hi_256/tokenizer_spe_bpe_v256"

echo "Downloading Hindi BPE tokenizer (vocab=256)..."
wget -q "$BASE/tokenizer.model"  -O tokenizer/hi_256/tokenizer.model && echo "  tokenizer.model OK"
wget -q "$BASE/tokenizer.vocab"  -O tokenizer/hi_256/tokenizer.vocab && echo "  tokenizer.vocab OK"

echo ""
echo "Done. Files saved to tokenizer/hi_256/"
ls -lh tokenizer/hi_256/