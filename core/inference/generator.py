"""Text generation with temperature, top-k, top-p and repetition penalty.

Generation is implemented step-by-step without a KV cache (correct and simple;
optimization planned for later). Token streaming decodes bytes incrementally so
multi-byte UTF-8 characters (umlauts, emoji) are never split incorrectly.
"""

from __future__ import annotations

import codecs
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from core.tokenizer import BYTE_DECODER, BPETokenizer


@dataclass
class GenerationConfig:
    max_new_tokens: int = 96
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    seed: Optional[int] = None
    stop_token_ids: Tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be >= 1.0")


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    elapsed_seconds: float
    tokens_per_second: float


def _apply_repetition_penalty(logits: torch.Tensor, ids: Sequence[int], penalty: float) -> None:
    if penalty == 1.0:
        return
    seen = set(int(i) for i in ids)
    for token_id in seen:
        if 0 <= token_id < logits.shape[0]:
            score = logits[token_id]
            logits[token_id] = score / penalty if score > 0 else score * penalty


def _sample_next(
    logits: torch.Tensor,
    config: GenerationConfig,
    generator: Optional[torch.Generator],
) -> int:
    if config.temperature <= 0.0:
        return int(torch.argmax(logits).item())

    scaled = logits / config.temperature

    if config.top_k > 0 and config.top_k < scaled.numel():
        kth = torch.topk(scaled, config.top_k).values[-1]
        scaled = torch.where(scaled < kth, torch.full_like(scaled, float("-inf")), scaled)

    if config.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = (cumulative - sorted_probs) > config.top_p
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(0, sorted_indices, sorted_logits)

    probs = torch.softmax(scaled, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(logits).item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _token_bytes(tokenizer: BPETokenizer, token_id: int) -> bytes:
    token = tokenizer.id_to_token(token_id)
    return bytes(BYTE_DECODER[ch] for ch in token)


def stream_generate(
    model: Any,
    tokenizer: BPETokenizer,
    prompt: str,
    config: Optional[GenerationConfig] = None,
    device: Optional[str | torch.device] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield {"type": "token", "text": ...} events and a final {"type": "done", ...}."""
    cfg = config or GenerationConfig()
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(tokenizer, BPETokenizer):
        raise TypeError("tokenizer must be a BPETokenizer")

    if device is None:
        try:
            dev = next(model.parameters()).device
        except (AttributeError, StopIteration):
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    max_seq_len = int(model.config.max_seq_len)
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    if len(prompt_ids) >= max_seq_len:
        raise ValueError(
            f"prompt is too long: {len(prompt_ids)} tokens, limit is {max_seq_len - 1} "
            f"(max_seq_len {max_seq_len}, at least one token must be generated)"
        )

    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    eos_ids.update(int(t) for t in cfg.stop_token_ids)

    forbidden = {
        token_id
        for token_id in (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.unk_token_id)
        if token_id is not None
    } - eos_ids

    generator: Optional[torch.Generator] = None
    if cfg.seed is not None:
        generator = torch.Generator(device=dev.type)
        generator.manual_seed(int(cfg.seed))

    model.eval()
    ids: List[int] = list(prompt_ids)
    generated: List[int] = []
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    emitted: List[str] = []
    max_new = min(cfg.max_new_tokens, max_seq_len - len(prompt_ids))
    finish_reason = "length"
    start = time.perf_counter()

    with torch.inference_mode():
        for _ in range(max_new):
            input_tensor = torch.tensor([ids], dtype=torch.long, device=dev)
            logits, _ = model(input_tensor)
            next_logits = logits[0, -1, :].float().clone()

            for token_id in forbidden:
                if 0 <= token_id < next_logits.shape[0]:
                    next_logits[token_id] = float("-inf")
            _apply_repetition_penalty(next_logits, ids, cfg.repetition_penalty)

            next_id = _sample_next(next_logits, cfg, generator)
            if next_id in eos_ids:
                finish_reason = "eos"
                break

            ids.append(next_id)
            generated.append(next_id)
            raw = _token_bytes(tokenizer, next_id)
            text_piece = decoder.decode(raw, final=False)
            if text_piece:
                emitted.append(text_piece)
                yield {"type": "token", "text": text_piece}

    tail = decoder.decode(b"", final=True)
    if tail:
        emitted.append(tail)
        yield {"type": "token", "text": tail}

    elapsed = max(1e-9, time.perf_counter() - start)
    yield {
        "type": "done",
        "text": "".join(emitted),
        "finish_reason": finish_reason,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(generated),
        "elapsed_seconds": round(elapsed, 3),
        "tokens_per_second": round(len(generated) / elapsed, 1),
        "token_ids": generated,
    }


def generate(
    model: Any,
    tokenizer: BPETokenizer,
    prompt: str,
    config: Optional[GenerationConfig] = None,
    device: Optional[str | torch.device] = None,
) -> GenerationResult:
    final: Optional[Dict[str, Any]] = None
    pieces: List[str] = []
    for event in stream_generate(model, tokenizer, prompt, config, device):
        if event["type"] == "token":
            pieces.append(event["text"])
        elif event["type"] == "done":
            final = event
    if final is None:  # pragma: no cover - stream always ends with done
        raise RuntimeError("generation ended without a done event")
    return GenerationResult(
        text=final["text"],
        token_ids=list(final["token_ids"]),
        prompt_tokens=final["prompt_tokens"],
        completion_tokens=final["completion_tokens"],
        finish_reason=final["finish_reason"],
        elapsed_seconds=final["elapsed_seconds"],
        tokens_per_second=final["tokens_per_second"],
    )
