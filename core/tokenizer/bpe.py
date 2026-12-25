"""Byte-level BPE tokenizer implemented from scratch (no external tokenizer library).

Design:
- Base vocabulary: special tokens (default 4) followed by 256 byte tokens.
- Pre-tokenization with a unicode-aware regex (letters incl. umlauts, numbers up to
  3 digits, punctuation, whitespace/newlines) before BPE merges are applied.
- Merges never cross pre-token boundaries.
- Byte-level encoding means every UTF-8 input is representable: there is no
  out-of-vocabulary failure mode.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SPECIAL_TOKENS: Tuple[str, ...] = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
FORMAT_NAME = "swiffers-bpe"
FORMAT_VERSION = 1

# Unicode-aware pre-tokenizer.
# Order matters:
#   1. English contractions
#   2. words (unicode letters, optional single leading space)
#   3. numbers split into groups of 1-3 digits
#   4. punctuation runs (optional leading space)
#   5. newlines (optional leading space)
#   6. horizontal whitespace runs
#   7. catch-all single character
PRETOKEN_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d"""
    r"""| ?[^\W\d_]+"""
    r"""| ?\d{1,3}"""
    r"""| ?[^\s\w]+"""
    r"""| ?\r?\n"""
    r"""| ?[^\S\r\n]+"""
    r"""|[\s\S]"""
)


def bytes_to_unicode() -> Dict[int, str]:
    """Reversible mapping of all 256 byte values to printable unicode characters.

    Follows the GPT-2 convention: printable latin-1 ranges stay as-is, remaining
    bytes are mapped to the unicode range starting at 256.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER: Dict[int, str] = bytes_to_unicode()
BYTE_DECODER: Dict[str, int] = {v: k for k, v in BYTE_ENCODER.items()}


class BPETokenizer:
    """Inference and persistence for a byte-level BPE vocabulary."""

    def __init__(
        self,
        vocab: Sequence[str],
        merges: Sequence[Tuple[str, str]],
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> None:
        if not isinstance(vocab, (list, tuple)) or not vocab:
            raise ValueError("vocab must be a non-empty sequence of token strings")
        if not isinstance(special_tokens, (list, tuple)):
            raise ValueError("special_tokens must be a sequence")

        specials = tuple(special_tokens)
        if len(set(specials)) != len(specials):
            raise ValueError("special_tokens must be unique")
        base_size = len(specials) + 256
        if len(vocab) < base_size:
            raise ValueError(
                f"vocab must contain at least {base_size} entries "
                f"({len(specials)} special + 256 byte tokens), got {len(vocab)}"
            )

        self.special_tokens: Tuple[str, ...] = specials
        self.vocab: List[str] = list(vocab)
        self.merges: List[Tuple[str, str]] = [(str(a), str(b)) for a, b in merges]

        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("vocab contains duplicate token strings")

        expected_bytes = [BYTE_ENCODER[b] for b in range(256)]
        if self.vocab[len(specials) : base_size] != expected_bytes:
            raise ValueError("byte tokens do not match the expected byte mapping")

        self._token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        self._special_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(specials)}
        self._byte_ids: List[int] = [len(specials) + b for b in range(256)]

        limit = len(self.vocab) - base_size
        if len(self.merges) != limit:
            raise ValueError(
                f"vocab/merges mismatch: expected {limit} merges for vocab size "
                f"{len(self.vocab)}, got {len(self.merges)}"
            )

        self._ranks: Dict[Tuple[int, int], int] = {}
        self._merge_to_id: Dict[Tuple[int, int], int] = {}
        for rank, (a, b) in enumerate(self.merges):
            if a not in self._token_to_id or b not in self._token_to_id:
                raise ValueError(f"merge references unknown token: ({a!r}, {b!r})")
            pair = (self._token_to_id[a], self._token_to_id[b])
            merged_id = base_size + rank
            if self.vocab[merged_id] != a + b:
                raise ValueError(
                    f"merge {rank} ({a!r}, {b!r}) does not match vocab entry at id {merged_id}"
                )
            self._ranks[pair] = rank
            self._merge_to_id[pair] = merged_id

        if specials:
            pattern = "|".join(re.escape(t) for t in sorted(specials, key=len, reverse=True))
            self._special_re: Optional[re.Pattern[str]] = re.compile(f"({pattern})")
        else:
            self._special_re = None

    # ------------------------------------------------------------------ props
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def bos_token_id(self) -> Optional[int]:
        return self._special_to_id.get("<|bos|>")

    @property
    def eos_token_id(self) -> Optional[int]:
        return self._special_to_id.get("<|eos|>")

    @property
    def pad_token_id(self) -> Optional[int]:
        return self._special_to_id.get("<|pad|>")

    @property
    def unk_token_id(self) -> Optional[int]:
        return self._special_to_id.get("<|unk|>")

    def token_to_id(self, token: str) -> Optional[int]:
        return self._token_to_id.get(token)

    def id_to_token(self, token_id: int) -> str:
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("token_id must be an int")
        if token_id < 0 or token_id >= len(self.vocab):
            raise ValueError(f"token id out of range: {token_id}")
        return self.vocab[token_id]

    def is_special(self, token_id: int) -> bool:
        return 0 <= token_id < len(self.special_tokens)

    # ---------------------------------------------------------------- encoding
    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = True,
    ) -> List[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        ids: List[int] = []
        if add_bos:
            if self.bos_token_id is None:
                raise ValueError("tokenizer has no <|bos|> token")
            ids.append(self.bos_token_id)

        if allow_special and self._special_re is not None and text:
            for part in self._special_re.split(text):
                if not part:
                    continue
                special_id = self._special_to_id.get(part)
                if special_id is not None:
                    ids.append(special_id)
                else:
                    ids.extend(self._encode_ordinary(part))
        else:
            ids.extend(self._encode_ordinary(text))

        if add_eos:
            if self.eos_token_id is None:
                raise ValueError("tokenizer has no <|eos|> token")
            ids.append(self.eos_token_id)
        return ids

    def encode_batch(self, texts: Iterable[str], **kwargs) -> List[List[int]]:
        return [self.encode(t, **kwargs) for t in texts]

    def _encode_ordinary(self, text: str) -> List[int]:
        if not text:
            return []
        ranks = self._ranks
        merge_to_id = self._merge_to_id
        byte_ids = self._byte_ids
        out: List[int] = []
        for match in PRETOKEN_RE.finditer(text):
            ids = [byte_ids[b] for b in match.group(0).encode("utf-8")]
            while len(ids) >= 2:
                best_rank: Optional[int] = None
                best_pair: Optional[Tuple[int, int]] = None
                for pair in zip(ids, ids[1:]):
                    rank = ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                first, second = best_pair
                merged_id = merge_to_id[best_pair]
                new_ids: List[int] = []
                i = 0
                n = len(ids)
                while i < n:
                    if i + 1 < n and ids[i] == first and ids[i + 1] == second:
                        new_ids.append(merged_id)
                        i += 2
                    else:
                        new_ids.append(ids[i])
                        i += 1
                ids = new_ids
            out.extend(ids)
        return out

    # ---------------------------------------------------------------- decoding
    def decode(self, ids: Iterable[int], *, skip_special: bool = True) -> str:
        byte_out = bytearray()
        for token_id in ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("token ids must be ints")
            if token_id < 0 or token_id >= len(self.vocab):
                raise ValueError(f"token id out of range: {token_id}")
            if token_id < len(self.special_tokens):
                if skip_special:
                    continue
                byte_out.extend(self.vocab[token_id].encode("utf-8"))
                continue
            token = self.vocab[token_id]
            try:
                byte_out.extend(BYTE_DECODER[ch] for ch in token)
            except KeyError as exc:  # pragma: no cover - guarded by validation
                raise ValueError(f"token {token_id} contains non-byte characters") from exc
        return bytes(byte_out).decode("utf-8", errors="replace")

    def decode_batch(self, sequences: Iterable[Iterable[int]], **kwargs) -> List[str]:
        return [self.decode(seq, **kwargs) for seq in sequences]

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "special_tokens": list(self.special_tokens),
            "vocab": list(self.vocab),
            "merges": [[a, b] for a, b in self.merges],
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "BPETokenizer":
        if not isinstance(data, Mapping):
            raise ValueError("tokenizer data must be a mapping")
        fmt = data.get("format", FORMAT_NAME)
        if fmt != FORMAT_NAME:
            raise ValueError(f"unsupported tokenizer format: {fmt!r}")
        version = data.get("version", FORMAT_VERSION)
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported tokenizer version: {version!r}")
        vocab = data.get("vocab")
        merges = data.get("merges", [])
        specials = data.get("special_tokens", list(SPECIAL_TOKENS))
        if not isinstance(vocab, list) or not all(isinstance(v, str) for v in vocab):
            raise ValueError("vocab must be a list of strings")
        if not isinstance(merges, list):
            raise ValueError("merges must be a list")
        parsed_merges: List[Tuple[str, str]] = []
        for item in merges:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("each merge must be a pair [a, b]")
            a, b = item
            if not isinstance(a, str) or not isinstance(b, str):
                raise ValueError("merge entries must be strings")
            parsed_merges.append((a, b))
        if not isinstance(specials, list) or not all(isinstance(s, str) for s in specials):
            raise ValueError("special_tokens must be a list of strings")
        return cls(vocab=vocab, merges=parsed_merges, special_tokens=specials)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        raw = Path(path).read_text(encoding="utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid tokenizer JSON in {path}: {exc}") from exc
        return cls.from_dict(data)


def pretoken_frequencies(texts: Iterable[str]) -> Counter:
    """Count pre-tokenized chunks across a corpus (used by training and tests)."""
    counts: Counter = Counter()
    for text in texts:
        for match in PRETOKEN_RE.finditer(text):
            counts[match.group(0)] += 1
    return counts
