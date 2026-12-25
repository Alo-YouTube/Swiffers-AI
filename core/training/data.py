"""Data pipeline: import, clean, deduplicate, split and tokenize text corpora.

CLI:
    python -m core.training.data --input data/raw/sample_corpus.txt \
        --tokenizer data/tokenized/tokenizer_demo.json \
        --output data/tokenized/demo --val-ratio 0.1 --seed 1337
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from core.tokenizer import BPETokenizer

TEXT_SUFFIXES = {".txt", ".md", ".text"}


def normalize_text(text: str) -> str:
    """Unicode-NFC, unified newlines, strip control chars and excess blank lines."""
    if not isinstance(text, str):
        raise TypeError("normalize_text expects a str")
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    cleaned = []
    for ch in text:
        if ch in ("\n", "\t"):
            cleaned.append(ch)
            continue
        category = unicodedata.category(ch)
        if category == "Cc":
            continue
        cleaned.append(ch)
    text = "".join(cleaned)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_segments(text: str) -> List[str]:
    """Split cleaned text into non-empty paragraphs (blank-line separated)."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    parts = re.split(r"\n\s*\n", normalized)
    return [part.strip() for part in parts if part.strip()]


def _segment_fingerprint(segment: str) -> str:
    collapsed = " ".join(segment.split()).casefold()
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def deduplicate_segments(segments: Iterable[str]) -> tuple[List[str], int]:
    seen: set[str] = set()
    unique: List[str] = []
    removed = 0
    for segment in segments:
        fingerprint = _segment_fingerprint(segment)
        if fingerprint in seen:
            removed += 1
            continue
        seen.add(fingerprint)
        unique.append(segment)
    return unique, removed


def iter_input_files(inputs: Sequence[str | Path]) -> List[Path]:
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
    unique_files: List[Path] = []
    seen = set()
    for path in files:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique_files.append(path)
    if not unique_files:
        raise FileNotFoundError("no input files found (directories are scanned for .txt/.md/.text)")
    return unique_files


def _encode_segments(
    segments: Sequence[str],
    tokenizer: BPETokenizer,
    append_eos: bool,
) -> np.ndarray:
    eos_id = tokenizer.eos_token_id
    if append_eos and eos_id is None:
        raise ValueError("append_eos requested but tokenizer has no <|eos|> token")
    ids: List[int] = []
    for segment in segments:
        ids.extend(tokenizer.encode(segment, allow_special=False))
        if append_eos:
            ids.append(int(eos_id))
    if not ids:
        return np.zeros((0,), dtype=np.uint16)
    max_id = max(ids)
    if max_id < 65536:
        return np.asarray(ids, dtype=np.uint16)
    return np.asarray(ids, dtype=np.uint32)


def prepare_dataset(
    input_paths: Sequence[str | Path],
    tokenizer: BPETokenizer,
    output_dir: str | Path,
    *,
    val_ratio: float = 0.1,
    seed: int = 1337,
    append_eos: bool = True,
) -> Dict[str, Any]:
    """Create train.bin, val.bin and meta.json from raw text files."""
    if not isinstance(tokenizer, BPETokenizer):
        raise TypeError("tokenizer must be a BPETokenizer")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    files = iter_input_files(input_paths)
    documents: List[Dict[str, Any]] = []
    seen_docs: set[str] = set()
    duplicate_docs = 0
    raw_bytes = 0
    for path in files:
        raw = path.read_bytes()
        raw_bytes += len(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_docs:
            duplicate_docs += 1
            continue
        seen_docs.add(digest)
        documents.append(
            {
                "file": str(path),
                "bytes": len(raw),
                "sha256": digest,
                "text": raw.decode("utf-8", errors="replace"),
            }
        )

    raw_segments: List[str] = []
    for doc in documents:
        raw_segments.extend(split_segments(doc["text"]))
    segments, duplicate_segments = deduplicate_segments(raw_segments)
    if not segments:
        raise ValueError("no usable text segments found in the input files")

    shuffled = list(segments)
    random.Random(seed).shuffle(shuffled)

    val_count = 0
    if len(shuffled) >= 2 and val_ratio > 0:
        val_count = max(1, round(len(shuffled) * val_ratio))
        val_count = min(val_count, len(shuffled) - 1)
    val_segments = shuffled[:val_count]
    train_segments = shuffled[val_count:]

    train_ids = _encode_segments(train_segments, tokenizer, append_eos)
    val_ids = _encode_segments(val_segments, tokenizer, append_eos)
    if train_ids.size == 0:
        raise ValueError("tokenized training split is empty")

    dtype_name = "uint16" if train_ids.dtype == np.uint16 and val_ids.dtype == np.uint16 else "uint32"

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.bin"
    val_path = out / "val.bin"
    train_ids.tofile(train_path)
    val_ids.astype(train_ids.dtype, copy=False).tofile(val_path)

    meta: Dict[str, Any] = {
        "format": "swiffers-tokenized-dataset-v1",
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "dtype": dtype_name,
        "append_eos": append_eos,
        "seed": seed,
        "val_ratio": val_ratio,
        "stats": {
            "input_files": len(files),
            "raw_bytes": raw_bytes,
            "documents": len(documents),
            "duplicate_documents_removed": duplicate_docs,
            "raw_segments": len(raw_segments),
            "segments": len(segments),
            "duplicate_segments_removed": duplicate_segments,
            "train_segments": len(train_segments),
            "val_segments": len(val_segments),
            "train_tokens": int(train_ids.size),
            "val_tokens": int(val_ids.size),
        },
        "sources": [
            {"file": doc["file"], "bytes": doc["bytes"], "sha256": doc["sha256"]}
            for doc in documents
        ],
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare tokenized train/val datasets for SWIFFERS")
    parser.add_argument("--input", nargs="+", required=True, help="text files or directories")
    parser.add_argument("--tokenizer", required=True, help="path to tokenizer JSON")
    parser.add_argument("--output", required=True, help="output directory for train.bin/val.bin/meta.json")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--no-eos", action="store_true", help="do not append <|eos|> after each segment")
    args = parser.parse_args(argv)

    try:
        tokenizer = BPETokenizer.load(args.tokenizer)
        meta = prepare_dataset(
            args.input,
            tokenizer,
            args.output,
            val_ratio=args.val_ratio,
            seed=args.seed,
            append_eos=not args.no_eos,
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps({"output": str(Path(args.output)), "stats": meta["stats"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
