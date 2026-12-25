"""CLI to train the SWIFFERS BPE tokenizer on text files or directories.

Usage:
    python -m core.tokenizer.train_tokenizer \
        --input data/raw --output data/tokenized/tokenizer.json \
        --vocab-size 4096 --min-frequency 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable, List

from .bpe import BPETokenizer, SPECIAL_TOKENS
from .trainer import train_bpe

TEXT_SUFFIXES = {".txt", ".md", ".text"}


def _iter_input_files(inputs: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"input not found: {path}")
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and child.suffix.lower() in TEXT_SUFFIXES:
                    files.append(child)
        else:
            raise ValueError(f"unsupported input path: {path}")
    unique: List[Path] = []
    seen = set()
    for f in files:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    if not unique:
        raise FileNotFoundError("no input files found (directories are scanned for .txt/.md/.text)")
    return unique


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the SWIFFERS byte-level BPE tokenizer")
    parser.add_argument("--input", nargs="+", required=True, help="text files or directories")
    parser.add_argument("--output", required=True, help="output path for tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-bytes", type=int, default=0, help="optional cap on corpus bytes (0 = no cap)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        files = _iter_input_files(args.input)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    texts: List[str] = []
    raw_bytes = 0
    for path in files:
        data = path.read_bytes()
        if args.max_bytes and raw_bytes + len(data) > args.max_bytes:
            data = data[: max(0, args.max_bytes - raw_bytes)]
        raw_bytes += len(data)
        texts.append(data.decode("utf-8", errors="replace"))
        if args.max_bytes and raw_bytes >= args.max_bytes:
            break

    start = time.perf_counter()

    def _log(merges_done: int, vocab_size: int, word_types: int) -> None:
        if not args.quiet:
            print(f"  merges {merges_done}/{vocab_size - len(SPECIAL_TOKENS) - 256} | word types {word_types}")

    try:
        tokenizer = train_bpe(
            texts,
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            special_tokens=SPECIAL_TOKENS,
            log=_log,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    out_path = tokenizer.save(args.output)
    elapsed = time.perf_counter() - start

    sample_ids = tokenizer.encode(texts[0][:2000]) if texts else []
    sample_text = texts[0][:2000] if texts else ""
    chars_per_token = len(sample_text) / len(sample_ids) if sample_ids else 0.0

    summary = {
        "files": len(files),
        "corpus_bytes": raw_bytes,
        "vocab_size": tokenizer.vocab_size,
        "merges": len(tokenizer.merges),
        "sample_chars_per_token": round(chars_per_token, 3),
        "elapsed_seconds": round(elapsed, 2),
        "output": str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
