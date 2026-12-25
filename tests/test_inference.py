from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from core.inference import (
    GenerationConfig,
    generate,
    load_checkpoint,
    resolve_device,
    stream_generate,
)
from core.model import ModelConfig, TransformerLM
from core.tokenizer import BYTE_ENCODER, SPECIAL_TOKENS, BPETokenizer
from core.training.train import save_checkpoint


def make_base_tokenizer() -> BPETokenizer:
    vocab = list(SPECIAL_TOKENS) + [BYTE_ENCODER[b] for b in range(256)]
    return BPETokenizer(vocab=vocab, merges=[], special_tokens=SPECIAL_TOKENS)


class DummyLM(torch.nn.Module):
    def __init__(self, force_id: int, max_seq_len: int = 32, vocab_size: int = 260) -> None:
        super().__init__()
        self.config = SimpleNamespace(max_seq_len=max_seq_len, vocab_size=vocab_size)
        self.force_id = force_id
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids):
        batch, seq = input_ids.shape
        logits = torch.zeros(batch, seq, self.config.vocab_size)
        logits[:, :, self.force_id] = 50.0
        return logits, None


def make_micro_checkpoint(tmp_path, step: int = 3):
    cfg = ModelConfig(
        vocab_size=260, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_seq_len=32
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    tokenizer = make_base_tokenizer()
    path = tmp_path / "model.pt"
    save_checkpoint(
        path,
        model=model,
        model_config=cfg,
        tokenizer=tokenizer,
        train_config={},
        step=step,
        val_loss=1.25,
        optimizer=None,
    )
    return path, model, cfg, tokenizer


def test_generation_config_validation():
    with pytest.raises(ValueError):
        GenerationConfig(max_new_tokens=0)
    with pytest.raises(ValueError):
        GenerationConfig(temperature=-0.1)
    with pytest.raises(ValueError):
        GenerationConfig(top_k=-1)
    with pytest.raises(ValueError):
        GenerationConfig(top_p=0.0)
    with pytest.raises(ValueError):
        GenerationConfig(repetition_penalty=0.9)


def test_greedy_stream_events_dummy():
    tok = make_base_tokenizer()
    model = DummyLM(force_id=100, max_seq_len=32)
    events = list(stream_generate(model, tok, "Hi", GenerationConfig(max_new_tokens=5, temperature=0.0)))
    assert events[-1]["type"] == "done"
    token_text = "".join(e["text"] for e in events if e["type"] == "token")
    done = events[-1]
    assert token_text == done["text"] == tok.decode(done["token_ids"])
    assert done["token_ids"] == [100] * 5
    assert done["finish_reason"] == "length"
    assert done["completion_tokens"] == 5
    assert done["prompt_tokens"] == len(tok.encode("Hi", add_bos=True))


def test_eos_and_stop_tokens_dummy():
    tok = make_base_tokenizer()
    model = DummyLM(force_id=tok.eos_token_id)
    done = list(stream_generate(model, tok, "Hi", GenerationConfig(max_new_tokens=5, temperature=0.0)))[-1]
    assert done["finish_reason"] == "eos"
    assert done["completion_tokens"] == 0
    assert done["text"] == ""

    model = DummyLM(force_id=100)
    events = list(
        stream_generate(
            model,
            tok,
            "Hi",
            GenerationConfig(max_new_tokens=5, temperature=0.0, stop_token_ids=(100,)),
        )
    )
    assert events[-1]["finish_reason"] == "eos"
    assert events[-1]["completion_tokens"] == 0


def test_forbidden_special_tokens_are_masked():
    tok = make_base_tokenizer()
    model = DummyLM(force_id=tok.pad_token_id)
    done = list(stream_generate(model, tok, "Hi", GenerationConfig(max_new_tokens=3, temperature=0.0)))[-1]
    assert tok.pad_token_id not in done["token_ids"]
    assert tok.bos_token_id not in done["token_ids"]
    assert tok.unk_token_id not in done["token_ids"]


def test_prompt_validation_dummy():
    tok = make_base_tokenizer()
    model = DummyLM(force_id=100, max_seq_len=8)
    with pytest.raises(ValueError):
        list(stream_generate(model, tok, "", GenerationConfig()))
    with pytest.raises(ValueError):
        list(stream_generate(model, tok, "   ", GenerationConfig()))
    with pytest.raises(ValueError):
        list(stream_generate(model, tok, "hello!!", GenerationConfig(max_new_tokens=1)))
    with pytest.raises(TypeError):
        list(stream_generate(model, "not-a-tokenizer", "Hi", GenerationConfig()))


def test_checkpoint_roundtrip_and_equivalence(tmp_path):
    path, model, cfg, tokenizer = make_micro_checkpoint(tmp_path, step=7)
    loaded = load_checkpoint(path, device="cpu")
    assert loaded.step == 7
    assert loaded.val_loss == pytest.approx(1.25)
    assert loaded.model_config == cfg
    assert loaded.tokenizer.to_dict() == tokenizer.to_dict()
    assert loaded.device.type == "cpu"
    assert loaded.params == loaded.model.num_parameters_exact()
    info = loaded.info()
    assert info["vocab_size"] == 260 and info["max_seq_len"] == 32

    x = torch.randint(0, 260, (2, 8))
    model.eval()
    with torch.no_grad():
        expected, _ = model(x)
        actual, _ = loaded.model(x)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_generate_real_model_deterministic_and_bounded(tmp_path):
    path, _, _, tokenizer = make_micro_checkpoint(tmp_path)
    loaded = load_checkpoint(path, device="cpu")
    cfg = GenerationConfig(
        max_new_tokens=8, temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.1, seed=123
    )
    a = generate(loaded.model, loaded.tokenizer, "Hallo", cfg, device=loaded.device)
    b = generate(loaded.model, loaded.tokenizer, "Hallo", cfg, device=loaded.device)
    assert a.token_ids == b.token_ids
    assert a.text == b.text
    assert a.text == tokenizer.decode(a.token_ids)
    assert a.completion_tokens <= 8
    assert a.finish_reason in ("length", "eos")
    assert set(a.token_ids).isdisjoint({0, 1, 3})
    assert all(0 <= i < tokenizer.vocab_size for i in a.token_ids)

    events = list(stream_generate(loaded.model, loaded.tokenizer, "Hallo", cfg, device="cpu"))
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert streamed == events[-1]["text"] == a.text


def test_generate_handles_multibyte_text(tmp_path):
    tok = make_base_tokenizer()
    model = DummyLM(force_id=4 + 0xC3)  # first byte of "ä" in UTF-8, then rest zero -> may replace
    events = list(stream_generate(model, tok, "Hi", GenerationConfig(max_new_tokens=4, temperature=0.0)))
    done = events[-1]
    assert done["text"] == "".join(e["text"] for e in events if e["type"] == "token")
    assert done["text"] == tok.decode(done["token_ids"])


def test_checkpoint_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt", device="cpu")

    bad = tmp_path / "bad.pt"
    torch.save({"format": "something-else"}, bad)
    with pytest.raises(ValueError):
        load_checkpoint(bad, device="cpu")

    path, _, cfg, tokenizer = make_micro_checkpoint(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["tokenizer"] = BPETokenizer(
        vocab=list(SPECIAL_TOKENS) + [BYTE_ENCODER[b] for b in range(256)] + ["!!"],
        merges=[("!", "!")],
        special_tokens=SPECIAL_TOKENS,
    ).to_dict()
    mismatch = tmp_path / "mismatch.pt"
    torch.save(payload, mismatch)
    with pytest.raises(ValueError):
        load_checkpoint(mismatch, device="cpu")


def test_resolve_device():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda")
    with pytest.raises(ValueError):
        resolve_device("tpu")
