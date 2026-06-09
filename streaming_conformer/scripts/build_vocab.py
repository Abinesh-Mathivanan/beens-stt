"""
    PYTHONPATH=. python streaming_conformer/scripts/build_vocab.py \
        --languages hindi \
        --output tokenizer/char_vocab.json \
        --limit 50000
"""
import argparse, os, sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", default=["hindi"])
    parser.add_argument("--output",    default="tokenizer/char_vocab.json")
    parser.add_argument("--limit",     type=int, default=50000)
    parser.add_argument("--hf_token",  default=None)
    args = parser.parse_args()

    from streaming_conformer.tokenizer.tokenizer import IndicTokenizer
    vocab = IndicTokenizer.build_char_vocab(
        languages=args.languages,
        output_path=args.output,
        hf_token=args.hf_token or os.environ.get("HF_TOKEN"),
        limit_per_lang=args.limit,
    )
    print(f"\nVocab size: {len(vocab)}")
    print("Done. Now update config/default.yaml:")
    print(f"  tokenizer:")
    print(f"    char_level: true")
    print(f"    char_vocab_path: {args.output}")
    print(f"    vocab_size: {len(vocab)}")

if __name__ == "__main__":
    main()