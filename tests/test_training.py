from __future__ import annotations

import json

import numpy as np
import pytest

from core.inference import load_checkpoint
from core.model import ModelConfig
from core.tokenizer import BYTE_ENCODER, SPECIAL_TOKENS, BPETokenizer
from core.training.data import (
    deduplicate_segments,
    normalize_text,
    prepare_dataset,
    split_segments,
)
from core.training.dataset import TokenDataset
from core.training.train import CHECKPOINT_FORMAT, lr_at, run_training


def make_base_tokenizer() -> BPETokenizer:
    vocab = list(SPECIAL_TOKENS) + [BYTE_ENCODER[b] for b in range(256)]
    return BPETokenizer(vocab=vocab, merges=[], special_tokens=SPECIAL_TOKENS)


def test_normalize_text():
    raw = "  Hallo\r\nWelt\x00!\r\n\r\n\r\n\r\nEnde  \t\n"
    out = normalize_text(raw)
    assert "\r" not in out and "\x00" not in out
    assert out == "Hallo\nWelt!\n\nEnde"
    assert normalize_text("   \n\n ") == ""
    with pytest.raises(TypeError):
        normalize_text(b"bytes")


def test_split_and_deduplicate_segments():
    text = "Absatz eins.\n\nAbsatz zwei.\n  \nAbsatz drei."
    assert split_segments(text) == ["Absatz eins.", "Absatz zwei.", "Absatz drei."]
    assert split_segments("") == []

    segments, removed = deduplicate_segments(
        ["Hallo Welt", "hallo   welt", "Anderer Satz", "HALLO WELT", "Anderer Satz!"]
    )
    assert removed == 2
    assert segments == ["Hallo Welt", "Anderer Satz", "Anderer Satz!"]


def test_prepare_dataset(tmp_path, base_tokenizer):
    corpus = tmp_path / "corpus.txt"
    paragraphs = [
        "Der erste Absatz mit Umlauten: äöüß.",
        "Der zweite Absatz mit Zahlen: 12345.",
        "Der dritte Absatz mit Code: def add(a, b): return a + b.",
        "Der vierte Absatz mit Englisch: The quick brown fox.",
        "Der fünfte Absatz ist kurz.",
        "Der erste Absatz mit Umlauten: äöüß.",  # duplicate
    ]
    corpus.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")

    out = tmp_path / "out"
    meta = prepare_dataset(
        [corpus], base_tokenizer, out, val_ratio=0.4, seed=7, append_eos=True
    )
    stats = meta["stats"]
    assert stats["input_files"] == 1
    assert stats["documents"] == 1
    assert stats["raw_segments"] == 6
    assert stats["segments"] == 5
    assert stats["duplicate_segments_removed"] == 1
    assert stats["train_segments"] == 3
    assert stats["val_segments"] == 2
    assert meta["dtype"] == "uint16"
    assert meta["tokenizer_vocab_size"] == 260
    assert meta["sources"][0]["sha256"]
    assert (out / "train.bin").is_file() and (out / "val.bin").is_file()
    assert (out / "meta.json").is_file()

    expected_tokens = sum(
        len(base_tokenizer.encode(seg, allow_special=False)) + 1
        for seg in [
            "Der erste Absatz mit Umlauten: äöüß.",
            "Der zweite Absatz mit Zahlen: 12345.",
            "Der dritte Absatz mit Code: def add(a, b): return a + b.",
            "Der vierte Absatz mit Englisch: The quick brown fox.",
            "Der fünfte Absatz ist kurz.",
        ]
    )
    assert stats["train_tokens"] + stats["val_tokens"] == expected_tokens

    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    val = np.fromfile(out / "val.bin", dtype=np.uint16)
    assert train.size == stats["train_tokens"]
    assert val.size == stats["val_tokens"]
    assert int(train.max()) < 260

    # Deterministic output for the same seed.
    out2 = tmp_path / "out2"
    prepare_dataset([corpus], base_tokenizer, out2, val_ratio=0.4, seed=7, append_eos=True)
    assert (out / "train.bin").read_bytes() == (out2 / "train.bin").read_bytes()
    assert (out / "val.bin").read_bytes() == (out2 / "val.bin").read_bytes()


def test_prepare_dataset_errors(tmp_path, base_tokenizer):
    empty = tmp_path / "empty.txt"
    empty.write_text("\n\n  \n", encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_dataset([empty], base_tokenizer, tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        prepare_dataset([tmp_path / "missing.txt"], base_tokenizer, tmp_path / "out")
    with pytest.raises(ValueError):
        prepare_dataset([empty], base_tokenizer, tmp_path / "out", val_ratio=1.0)
    with pytest.raises(TypeError):
        prepare_dataset([empty], "not-a-tokenizer", tmp_path / "out")

    corpus = tmp_path / "one.txt"
    corpus.write_text("Nur ein Absatz, der lang genug ist.", encoding="utf-8")
    meta = prepare_dataset([corpus], base_tokenizer, tmp_path / "single", val_ratio=0.1)
    assert meta["stats"]["val_segments"] == 0
    assert meta["stats"]["val_tokens"] == 0


def test_token_dataset(tmp_path):
    path = tmp_path / "tokens.bin"
    np.arange(100, dtype=np.uint16).tofile(path)
    ds = TokenDataset(path, "uint16")
    assert len(ds) == 100
    assert ds.max_token_id() == 99
    rng = np.random.default_rng(0)
    x, y = ds.random_batch(4, 8, rng)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert x.dtype.is_floating_point is False
    assert (y[:, :-1] == x[:, 1:]).all()
    assert (y[:, -1] == x[:, -1] + 1).all()
    assert int(x.min()) >= 0 and int(y.max()) <= 99

    with pytest.raises(ValueError):
        ds.random_batch(4, 100, rng)
    with pytest.raises(ValueError):
        TokenDataset(path, "float32")
    with pytest.raises(FileNotFoundError):
        TokenDataset(tmp_path / "missing.bin")

    short = tmp_path / "short.bin"
    np.arange(5, dtype=np.uint16).tofile(short)
    with pytest.raises(ValueError):
        TokenDataset(short).random_batch(1, 8, rng)


def test_lr_schedule():
    assert lr_at(1, 100, 10, 1e-3, 1e-4) == pytest.approx(1e-4)
    assert lr_at(5, 100, 10, 1e-3, 1e-4) == pytest.approx(5e-4)
    assert lr_at(10, 100, 10, 1e-3, 1e-4) == pytest.approx(1e-3)
    mid = lr_at(55, 100, 10, 1e-3, 1e-4)
    assert 1e-4 < mid < 1e-3
    assert lr_at(100, 100, 10, 1e-3, 1e-4) == pytest.approx(1e-4)


def _make_training_setup(tmp_path, max_steps: int = 20):
    root = tmp_path / "proj"
    (root / "config").mkdir(parents=True)
    (root / "data").mkdir(parents=True)
    tokenizer = make_base_tokenizer()
    tokenizer.save(root / "tokenizer.json")

    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_seq_len=32,
    )
    (root / "config" / "model.json").write_text(json.dumps(model_config.to_dict()), encoding="utf-8")

    np.full(256, 5, dtype=np.uint16).tofile(root / "data" / "train.bin")
    np.full(128, 5, dtype=np.uint16).tofile(root / "data" / "val.bin")

    config = {
        "model_config": "config/model.json",
        "tokenizer_path": "tokenizer.json",
        "data": {
            "train_bin": "data/train.bin",
            "val_bin": "data/val.bin",
            "dtype": "uint16",
            "seq_len": 16,
        },
        "optimizer": {
            "lr": 0.01,
            "min_lr": 0.001,
            "weight_decay": 0.0,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip": 1.0,
            "warmup_steps": 2,
            "max_steps": max_steps,
        },
        "runtime": {
            "device": "cpu",
            "amp": "off",
            "batch_size": 2,
            "grad_accum_steps": 2,
            "eval_interval": 10,
            "eval_batches": 2,
            "checkpoint_interval": 10,
            "keep_last_checkpoints": 2,
            "log_interval": 100,
            "out_dir": "checkpoints",
            "seed": 123,
        },
    }
    return root, config


def test_training_smoke_checkpoint_and_resume(tmp_path):
    root, config = _make_training_setup(tmp_path, max_steps=20)
    summary = run_training(config, root=root, quiet=True)

    assert summary["final_step"] == 20
    assert summary["start_step"] == 0
    assert summary["completed_steps"] == 20
    assert summary["skipped_steps"] == 0
    assert summary["device"] == "cpu"
    assert summary["amp"] is False
    assert summary["params"] > 0
    assert summary["first_train_loss"] is not None
    assert summary["last_train_loss"] is not None
    assert summary["last_train_loss"] < summary["first_train_loss"] * 0.7
    assert summary["final_val_loss"] is not None
    assert summary["tokens_seen"] == 20 * 2 * 2 * 16

    out = root / "checkpoints"
    assert (out / "final.pt").is_file()
    assert (out / "best.pt").is_file()
    assert sorted(p.name for p in out.glob("step_*.pt")) == ["step_000010.pt", "step_000020.pt"]

    loaded = load_checkpoint(out / "final.pt", device="cpu")
    assert loaded.step == 20
    assert loaded.model_config.vocab_size == 260
    assert loaded.tokenizer.vocab_size == 260
    assert loaded.params == summary["params"]
    assert loaded.val_loss == pytest.approx(summary["final_val_loss"])

    import torch

    payload = torch.load(out / "final.pt", map_location="cpu", weights_only=False)
    assert payload["format"] == CHECKPOINT_FORMAT
    assert payload["optimizer"] is not None
    assert payload["train_config"]["optimizer"]["max_steps"] == 20

    # Resume for 6 more steps.
    resumed_config = json.loads(json.dumps(config))
    resumed_config["optimizer"]["max_steps"] = 26
    resumed = run_training(
        resumed_config,
        root=root,
        resume=out / "step_000020.pt",
        quiet=True,
    )
    assert resumed["start_step"] == 20
    assert resumed["final_step"] == 26
    assert resumed["completed_steps"] == 6
    assert resumed["last_train_loss"] < resumed["first_train_loss"]
    assert (out / "final.pt").is_file()
    loaded_after = load_checkpoint(out / "final.pt", device="cpu")
    assert loaded_after.step == 26


def test_training_validation_errors(tmp_path):
    root, config = _make_training_setup(tmp_path)
    bad = json.loads(json.dumps(config))
    bad["model_config"] = "config/missing.json"
    with pytest.raises(FileNotFoundError):
        run_training(bad, root=root, quiet=True)

    bad = json.loads(json.dumps(config))
    bad["data"]["seq_len"] = 999
    with pytest.raises(ValueError):
        run_training(bad, root=root, quiet=True)

    bad = json.loads(json.dumps(config))
    bad["runtime"]["amp"] = "fp64"
    with pytest.raises(ValueError):
        run_training(bad, root=root, quiet=True)

    with pytest.raises(FileNotFoundError):
        run_training(config, root=root, resume=root / "nope.pt", quiet=True)

    bad = json.loads(json.dumps(config))
    bad["data"]["train_bin"] = "data/missing.bin"
    with pytest.raises(FileNotFoundError):
        run_training(bad, root=root, quiet=True)

    # Token ids outside the model vocabulary must be rejected.
    root2, config2 = _make_training_setup(tmp_path / "second")
    np.full(256, 999, dtype=np.uint16).tofile(root2 / "data" / "train.bin")
    with pytest.raises(ValueError):
        run_training(config2, root=root2, quiet=True)
