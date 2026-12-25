from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.model import ModelConfig  # noqa: E402
from core.tokenizer import BYTE_ENCODER, SPECIAL_TOKENS, BPETokenizer  # noqa: E402


def make_base_tokenizer() -> BPETokenizer:
    """Byte-level tokenizer without merges (vocab 260), fast and lossless."""
    vocab = list(SPECIAL_TOKENS) + [BYTE_ENCODER[b] for b in range(256)]
    return BPETokenizer(vocab=vocab, merges=[], special_tokens=SPECIAL_TOKENS)


@pytest.fixture(scope="session")
def base_tokenizer() -> BPETokenizer:
    return make_base_tokenizer()


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def micro_config() -> ModelConfig:
    return ModelConfig.load(ROOT / "config" / "model_micro.json")


@pytest.fixture(scope="session")
def tiny_config() -> ModelConfig:
    return ModelConfig.load(ROOT / "config" / "model_tiny.json")


GERMAN_TEXT = (
    "Der schnelle braune Fuchs springt über den faulen Hund. "
    "Zwölf Boxkämpfer jagen Eva quer über den großen Sylter Deich. "
    "Die Sonne scheint heute sehr schön über der Stadt München."
)

ENGLISH_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs. "
    "Sphinx of black quartz, judge my vow!"
)


@pytest.fixture(scope="session")
def sample_texts() -> list[str]:
    corpus = "\n".join(
        [
            GERMAN_TEXT,
            ENGLISH_TEXT,
            "Benutzer: Hallo! Wie geht es dir heute? Assistent: Mir geht es gut, danke.",
            "Numbers: 0 1 2 3 42 100 1234 9876543210, prices: 19,99 EUR and $42.50.",
            "Code: def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n",
        ]
    )
    return [corpus] * 8
