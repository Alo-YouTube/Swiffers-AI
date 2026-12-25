from __future__ import annotations

import json

import pytest

from core.tokenizer import (
    BPETokenizer,
    PRETOKEN_RE,
    SPECIAL_TOKENS,
    train_bpe,
)
from core.tokenizer.trainer import train_bpe as train_bpe_direct


@pytest.fixture(scope="module")
def tokenizer(sample_texts) -> BPETokenizer:
    return train_bpe(sample_texts, vocab_size=320, min_frequency=2)


def test_base_vocab_layout(tokenizer):
    assert tokenizer.vocab_size >= len(SPECIAL_TOKENS) + 256
    assert tokenizer.vocab[0] == "<|pad|>"
    assert tokenizer.vocab[1] == "<|bos|>"
    assert tokenizer.vocab[2] == "<|eos|>"
    assert tokenizer.vocab[3] == "<|unk|>"
    assert tokenizer.bos_token_id == 1
    assert tokenizer.eos_token_id == 2
    assert tokenizer.pad_token_id == 0
    assert len(tokenizer.merges) == tokenizer.vocab_size - len(SPECIAL_TOKENS) - 256


def test_roundtrip_multilingual(tokenizer):
    texts = [
        "",
        "Hallo Welt",
        "Größe, Öl, Äpfel, Übermut, Straße, Fußgängerzone",
        "The quick brown fox jumps over the lazy dog.",
        "Zahlen: 0 1 42 1234 9876543210 und 3,14159",
        "Satzzeichen: !?.,;:()[]{}<>\"'`~@#$%^&*-_=+/\\|",
        "Zeilen\numbruch\r\nund\tTabs   mit   Leerzeichen",
        "Emoji: 😀🚀👍 und Chinesisch: 你好，世界",
        "Кириллица: Привет мир",
        "def f(x):\n    return x ** 2  # comment\n",
    ]
    for text in texts:
        ids = tokenizer.encode(text)
        assert all(0 <= i < tokenizer.vocab_size for i in ids)
        assert tokenizer.decode(ids) == text


def test_compression_on_repetitive_text(tokenizer, sample_texts):
    text = sample_texts[0] * 4
    ids = tokenizer.encode(text)
    assert 0 < len(ids) < len(text.encode("utf-8"))
    assert len(text) / len(ids) > 1.4


def test_pretokenization_splits_numbers_and_words():
    chunks = PRETOKEN_RE.findall("Hallo Welt! 12345 und 67,89 EUR")
    assert chunks == ["Hallo", " Welt", "!", " 123", "45", " und", " 67", ",", "89", " EUR"]


def test_encode_with_special_tokens(tokenizer):
    ids = tokenizer.encode("<|bos|>Hallo<|eos|>", add_bos=False, add_eos=False)
    assert ids[0] == tokenizer.bos_token_id
    assert ids[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(ids) == "Hallo"
    assert tokenizer.decode(ids, skip_special=False) == "<|bos|>Hallo<|eos|>"

    ids2 = tokenizer.encode("Hallo", add_bos=True, add_eos=True)
    assert ids2[0] == 1 and ids2[-1] == 2

    plain = tokenizer.encode("<|bos|>Hallo", allow_special=False)
    assert tokenizer.bos_token_id not in plain or len(plain) > 1
    assert tokenizer.decode(plain) == "<|bos|>Hallo"


def test_special_tokens_do_not_break_unknown_text(tokenizer):
    weird = "<|bos|><|unknown|><|eos|>"
    ids = tokenizer.encode(weird)
    assert ids[0] == 1 and ids[-1] == 2
    assert tokenizer.decode(ids, skip_special=False) == weird


def test_training_is_deterministic(sample_texts):
    a = train_bpe(sample_texts, vocab_size=300, min_frequency=2)
    b = train_bpe_direct(sample_texts, vocab_size=300, min_frequency=2)
    assert a.to_dict() == b.to_dict()


def test_min_frequency_limits_merges():
    texts = ["abcabd abeabf abgabh abiabj"] * 2
    tok = train_bpe(texts, vocab_size=1000, min_frequency=2)
    assert tok.vocab_size < 1000
    tok_high = train_bpe(texts, vocab_size=1000, min_frequency=10_000)
    assert tok_high.vocab_size == len(SPECIAL_TOKENS) + 256
    assert tok_high.merges == []


def test_save_load_roundtrip(tokenizer, tmp_path):
    path = tokenizer.save(tmp_path / "tokenizer.json")
    loaded = BPETokenizer.load(path)
    assert loaded.to_dict() == tokenizer.to_dict()
    for text in ["Hallo Welt", "The quick brown fox", "12345 !?"]:
        assert loaded.encode(text) == tokenizer.encode(text)
        assert loaded.decode(tokenizer.encode(text)) == text


def test_from_dict_rejects_corrupt_data(tokenizer):
    data = tokenizer.to_dict()
    with pytest.raises(ValueError):
        BPETokenizer.from_dict({**data, "format": "other"})
    with pytest.raises(ValueError):
        BPETokenizer.from_dict({**data, "version": 99})
    with pytest.raises(ValueError):
        BPETokenizer.from_dict({**data, "vocab": data["vocab"][:10]})
    bad_vocab = list(data["vocab"])
    bad_vocab[-1] = bad_vocab[-1] + "x"
    with pytest.raises(ValueError):
        BPETokenizer.from_dict({**data, "vocab": bad_vocab})
    with pytest.raises(ValueError):
        BPETokenizer.from_dict({**data, "merges": data["merges"][:1]})
    with pytest.raises(ValueError):
        BPETokenizer.from_dict("not a mapping")


def test_invalid_arguments(sample_texts):
    with pytest.raises(ValueError):
        train_bpe(sample_texts, vocab_size=10)
    with pytest.raises(ValueError):
        train_bpe(sample_texts, vocab_size=300, min_frequency=0)
    with pytest.raises(ValueError):
        train_bpe([], vocab_size=300)
    with pytest.raises(ValueError):
        train_bpe(sample_texts, vocab_size=300, special_tokens=["a", "a"])
    with pytest.raises(TypeError):
        train_bpe([123], vocab_size=300)


def test_tokenizer_input_validation(tokenizer):
    with pytest.raises(TypeError):
        tokenizer.encode(b"bytes")
    with pytest.raises(ValueError):
        tokenizer.decode([tokenizer.vocab_size + 5])
    with pytest.raises(ValueError):
        tokenizer.decode([-1])
    with pytest.raises(TypeError):
        tokenizer.decode(["1"])
    with pytest.raises(TypeError):
        tokenizer.decode([True])
    with pytest.raises(ValueError):
        tokenizer.id_to_token(99999)


def test_batch_helpers(tokenizer):
    texts = ["Hallo Welt", "Hello world"]
    batch = tokenizer.encode_batch(texts)
    assert len(batch) == 2
    assert tokenizer.decode_batch(batch) == texts


def test_missing_input_file_error(tmp_path):
    from core.tokenizer.train_tokenizer import main

    code = main(["--input", str(tmp_path / "missing.txt"), "--output", str(tmp_path / "out.json")])
    assert code == 2
    assert not (tmp_path / "out.json").exists()


def test_cli_trains_and_writes_json(tmp_path):
    from core.tokenizer.train_tokenizer import main

    src = tmp_path / "corpus.txt"
    src.write_text(("Hallo Welt! Dies ist ein Test. " * 30 + "\n") * 5, encoding="utf-8")
    out = tmp_path / "tok" / "tokenizer.json"
    code = main(["--input", str(tmp_path), "--output", str(out), "--vocab-size", "300", "--quiet"])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["format"] == "swiffers-bpe"
    tok = BPETokenizer.load(out)
    assert len(SPECIAL_TOKENS) + 256 <= tok.vocab_size <= 300
    assert len(tok.merges) == tok.vocab_size - len(SPECIAL_TOKENS) - 256
    assert tok.decode(tok.encode("Hallo Welt")) == "Hallo Welt"
