"""Incremental BPE training for the from-scratch tokenizer."""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .bpe import (
    BYTE_ENCODER,
    PRETOKEN_RE,
    SPECIAL_TOKENS,
    BPETokenizer,
)

LogCallback = Optional[Callable[[int, int, int], None]]


def train_bpe(
    texts: Iterable[str],
    vocab_size: int,
    min_frequency: int = 2,
    special_tokens: Sequence[str] = SPECIAL_TOKENS,
    verbose: bool = False,
    log: LogCallback = None,
) -> BPETokenizer:
    """Train a byte-level BPE tokenizer from raw texts.

    The algorithm is deterministic for a given corpus and uses incremental pair
    statistics so only words affected by the latest merge are recomputed.
    """
    if not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    if not isinstance(min_frequency, int) or min_frequency < 1:
        raise ValueError("min_frequency must be at least 1")
    specials = tuple(special_tokens)
    if len(set(specials)) != len(specials):
        raise ValueError("special_tokens must be unique")
    base_size = len(specials) + 256
    if vocab_size < base_size:
        raise ValueError(f"vocab_size must be at least {base_size}, got {vocab_size}")

    word_freq: Counter = Counter()
    total_chars = 0
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("train_bpe expects an iterable of strings")
        total_chars += len(text)
        for match in PRETOKEN_RE.finditer(text):
            word_freq[match.group(0)] += 1

    if not word_freq:
        raise ValueError("cannot train BPE on empty corpus")

    vocab: List[str] = list(specials) + [BYTE_ENCODER[b] for b in range(256)]
    merges: List[Tuple[str, str]] = []

    base = len(specials)
    words: List[Tuple[int, ...]] = []
    freqs: List[int] = []
    for pretoken in sorted(word_freq):
        words.append(tuple(base + b for b in pretoken.encode("utf-8")))
        freqs.append(word_freq[pretoken])

    pair_counts: Counter = Counter()
    pair_words: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for idx, word in enumerate(words):
        freq = freqs[idx]
        for pair in zip(word, word[1:]):
            pair_counts[pair] += freq
            pair_words[pair].add(idx)

    heap: List[Tuple[int, Tuple[int, int]]] = [
        (-count, pair) for pair, count in pair_counts.items()
    ]
    heapq.heapify(heap)

    while len(vocab) < vocab_size:
        best: Optional[Tuple[int, int]] = None
        while heap:
            neg_count, pair = heapq.heappop(heap)
            current = pair_counts.get(pair, 0)
            if current == -neg_count and current >= min_frequency:
                best = pair
                break
        if best is None:
            break

        first, second = best
        new_id = len(vocab)
        first_str, second_str = vocab[first], vocab[second]
        vocab.append(first_str + second_str)
        merges.append((first_str, second_str))

        affected = list(pair_words.pop(best, ()))
        touched: Set[Tuple[int, int]] = set()
        for idx in affected:
            word = words[idx]
            freq = freqs[idx]
            new_word_list: List[int] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == first and word[i + 1] == second:
                    new_word_list.append(new_id)
                    i += 2
                else:
                    new_word_list.append(word[i])
                    i += 1
            new_word = tuple(new_word_list)
            if new_word == word:
                continue

            old_pairs = set(zip(word, word[1:]))
            new_pairs = set(zip(new_word, new_word[1:]))
            removed = old_pairs - new_pairs
            added = new_pairs - old_pairs

            for pair in removed:
                remaining = pair_counts.get(pair, 0) - freq
                if remaining > 0:
                    pair_counts[pair] = remaining
                else:
                    pair_counts.pop(pair, None)
                    remaining = 0
                pair_words[pair].discard(idx)
                touched.add(pair)
            for pair in added:
                pair_counts[pair] += freq
                pair_words[pair].add(idx)
                touched.add(pair)
            words[idx] = new_word

        pair_counts.pop(best, None)
        for pair in touched:
            count = pair_counts.get(pair, 0)
            if count >= min_frequency:
                heapq.heappush(heap, (-count, pair))

        if log is not None and (len(merges) % 256 == 0):
            log(len(merges), vocab_size, len(words))

    if verbose and log is None:
        # No logger supplied; nothing to do beyond returning the tokenizer.
        pass

    return BPETokenizer(vocab=vocab, merges=merges, special_tokens=specials)
