"""Download a reproducible public-domain Project Gutenberg corpus.

Usage:
    python scripts/fetch_corpus.py --per-language-mb 35 --languages de,en

Writes text files to data/raw/corpus/<lang>/<id>.txt and a manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
BOOK_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
USER_AGENT = "SWIFFERS-corpus-fetcher/1.0 (local research)"
EXCLUDE_WORDS = (
    "dictionary",
    "woerterbuch",
    "wörterbuch",
    "encyclop",
    "glossary",
    "catalog",
    "periodical",
    "almanac",
    "yearbook",
)


def _download(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _eligible(row: dict[str, str]) -> bool:
    if row.get("Type") != "Text" or not row.get("Authors", "").strip():
        return False
    boards = " ".join(
        (row.get("Bookshelves", ""), row.get("Subjects", ""), row.get("Title", ""))
    ).casefold()
    if any(word in boards for word in EXCLUDE_WORDS):
        return False
    return row.get("LoCC", "").startswith("P") or "fiction" in boards or "literature" in boards


def _fetch_book(row: dict[str, str], lang: str, out_dir: Path, min_bytes: int, max_bytes: int):
    book_id = row["Text#"].strip()
    url = BOOK_URL.format(id=book_id)
    try:
        raw = _download(url)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "id": book_id, "reason": str(exc)}
    if len(raw) < min_bytes:
        return {"ok": False, "id": book_id, "reason": f"too small ({len(raw)} bytes)"}
    if len(raw) > max_bytes:
        return {"ok": False, "id": book_id, "reason": f"too large ({len(raw)} bytes)"}
    text = raw.decode("utf-8", errors="replace")
    if len(text) < min_bytes // 2:
        return {"ok": False, "id": book_id, "reason": "not utf-8 text"}
    target = out_dir / f"{book_id}.txt"
    target.write_text(text, encoding="utf-8")
    return {
        "ok": True,
        "id": book_id,
        "language": lang,
        "title": row.get("Title", ""),
        "authors": row.get("Authors", ""),
        "url": url,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch Project Gutenberg training corpus")
    parser.add_argument("--root", default="data/raw/corpus", help="corpus output directory")
    parser.add_argument("--languages", default="de,en")
    parser.add_argument("--per-language-mb", type=float, default=35.0)
    parser.add_argument("--min-file-kb", type=int, default=20)
    parser.add_argument("--max-file-kb", type=int, default=2500)
    parser.add_argument("--max-books", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    catalog_path = root / "pg_catalog.csv"
    if not catalog_path.exists():
        print("downloading Gutenberg catalog...", flush=True)
        catalog_path.write_bytes(_download(CATALOG_URL, timeout=120))
    rows = list(csv.DictReader(catalog_path.open(encoding="utf-8", errors="replace")))
    rng = random.Random(args.seed)
    manifest: list[dict] = []
    target_bytes = int(args.per_language_mb * 1024 * 1024)

    for lang in [item.strip() for item in args.languages.split(",") if item.strip()]:
        candidates = [
            row
            for row in rows
            if row.get("Language") == lang and _eligible(row)
        ]
        rng.shuffle(candidates)
        candidates = candidates[: args.max_books]
        out_dir = root / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        total = 0
        done = 0
        start = time.perf_counter()
        batch_size = 16
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start_index in range(0, len(candidates), batch_size):
                if total >= target_bytes:
                    break
                batch = candidates[start_index : start_index + batch_size]
                futures = [
                    pool.submit(
                        _fetch_book,
                        row,
                        lang,
                        out_dir,
                        args.min_file_kb * 1024,
                        args.max_file_kb * 1024,
                    )
                    for row in batch
                ]
                for future in as_completed(futures):
                    done += 1
                    result = future.result()
                    if result["ok"]:
                        # Skip duplicates by content hash within the manifest.
                        if any(entry.get("sha256") == result["sha256"] for entry in manifest):
                            (out_dir / f"{result['id']}.txt").unlink(missing_ok=True)
                            continue
                        manifest.append(result)
                        total += result["bytes"]
                    if done % 20 == 0:
                        print(
                            f"[{lang}] checked {done} | accepted {sum(1 for e in manifest if e['language'] == lang)} | "
                            f"{total / 1048576:.1f} MB",
                            flush=True,
                        )
        print(
            f"[{lang}] done: {sum(1 for e in manifest if e['language'] == lang)} books, "
            f"{total / 1048576:.1f} MB in {time.perf_counter() - start:.0f}s",
            flush=True,
        )

    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"manifest: {root / 'manifest.json'} ({len(manifest)} books)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
