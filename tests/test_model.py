from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F

from core.model import ModelConfig, TransformerLM


def make_batch(batch: int = 2, seq: int = 8, vocab: int = 256, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq), generator=gen)
    y = torch.randint(0, vocab, (batch, seq), generator=gen)
    return x, y


def test_config_files_valid(tiny_config, micro_config):
    assert tiny_config.d_model % tiny_config.n_heads == 0
    assert micro_config.max_seq_len == 32


def test_tiny_model_parameter_count(tiny_config):
    model = TransformerLM(tiny_config)
    unique = model.num_parameters_exact()
    expected = 5_904_896
    assert unique == expected
    assert 5_000_000 <= unique <= 15_000_000
    assert model.num_parameters() == expected
    assert model.lm_head.weight is model.wte.weight
    assert model.num_parameters(non_embedding=True) == expected - (
        tiny_config.vocab_size * tiny_config.d_model + tiny_config.max_seq_len * tiny_config.d_model
    )


def test_untied_weights_differ(micro_config):
    cfg = ModelConfig.from_dict({**micro_config.to_dict(), "tie_weights": False})
    model = TransformerLM(cfg)
    assert model.lm_head.weight is not model.wte.weight
    assert model.num_parameters_exact() > TransformerLM(micro_config).num_parameters_exact()


def test_forward_shapes_and_loss(micro_config):
    model = TransformerLM(micro_config).eval()
    x, y = make_batch(vocab=micro_config.vocab_size)
    logits, loss = model(x)
    assert logits.shape == (2, 8, micro_config.vocab_size)
    assert loss is None
    logits2, loss2 = model(x, y)
    assert torch.allclose(logits, logits2)
    assert loss2 is not None and loss2.ndim == 0
    expected = F.cross_entropy(logits.reshape(-1, micro_config.vocab_size), y.reshape(-1))
    assert torch.allclose(loss2, expected)
    assert torch.isfinite(loss2)


def test_ignore_index_is_supported(micro_config):
    model = TransformerLM(micro_config)
    x, y = make_batch(vocab=micro_config.vocab_size)
    y[:, :3] = -100
    _, loss = model(x, y)
    assert loss is not None and torch.isfinite(loss)


def test_causal_masking(micro_config):
    torch.manual_seed(1)
    model = TransformerLM(micro_config).eval()
    x = torch.randint(0, micro_config.vocab_size, (1, 10))
    x_alt = x.clone()
    x_alt[:, 6:] = torch.randint(0, micro_config.vocab_size, (1, 4))
    with torch.no_grad():
        logits_a, _ = model(x)
        logits_b, _ = model(x_alt)
    assert torch.allclose(logits_a[:, :6], logits_b[:, :6], atol=1e-6)
    assert not torch.allclose(logits_a[:, 6:], logits_b[:, 6:])


def test_positions_matter(micro_config):
    model = TransformerLM(micro_config).eval()
    a = torch.tensor([[5, 6, 7, 8]])
    b = torch.tensor([[5, 6, 7, 8]])
    with torch.no_grad():
        la, _ = model(a)
        lb, _ = model(b)
    assert torch.allclose(la, lb)
    c = torch.tensor([[5, 6, 8, 7]])
    with torch.no_grad():
        lc, _ = model(c)
    assert not torch.allclose(la, lc)


def test_backward_populates_gradients(micro_config):
    model = TransformerLM(micro_config)
    x, y = make_batch(vocab=micro_config.vocab_size)
    _, loss = model(x, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_overfit_single_batch(micro_config):
    torch.manual_seed(7)
    model = TransformerLM(micro_config)
    x, y = make_batch(batch=2, seq=8, vocab=micro_config.vocab_size, seed=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.3
    assert losses[-1] < 1.0


def test_save_and_load_state_roundtrip(micro_config, tmp_path):
    torch.manual_seed(11)
    model = TransformerLM(micro_config).eval()
    x, _ = make_batch(vocab=micro_config.vocab_size)
    with torch.no_grad():
        before, _ = model(x)
    path = tmp_path / "model.pt"
    torch.save(
        {"model": model.state_dict(), "config": micro_config.to_dict()},
        path,
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    loaded = TransformerLM(ModelConfig.from_dict(payload["config"])).eval()
    loaded.load_state_dict(payload["model"])
    with torch.no_grad():
        after, _ = loaded(x)
    assert torch.allclose(before, after, atol=1e-6)


def test_training_mode_uses_dropout():
    cfg = ModelConfig(vocab_size=64, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=8, dropout=0.5)
    model = TransformerLM(cfg)
    x = torch.randint(0, 64, (2, 8))
    model.train()
    torch.manual_seed(0)
    a, _ = model(x)
    torch.manual_seed(1)
    b, _ = model(x)
    assert not torch.allclose(a, b)
    model.eval()
    assert torch.allclose(model(x)[0], model(x)[0])


def test_invalid_configs_and_inputs(micro_config):
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        ModelConfig(dropout=1.0)
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=10, pad_token_id=10)
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"unknown": 1})
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"d_model": "big"})
    with pytest.raises(ValueError):
        ModelConfig.from_dict([1, 2])

    model = TransformerLM(micro_config)
    with pytest.raises(ValueError):
        model(torch.zeros((8,), dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.zeros((1, micro_config.max_seq_len + 1), dtype=torch.long))
    x = torch.zeros((1, 4), dtype=torch.long)
    with pytest.raises(ValueError):
        model(x, torch.zeros((1, 5), dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.zeros((1, 0), dtype=torch.long))
    with pytest.raises(TypeError):
        TransformerLM({"vocab_size": 64})


def test_config_roundtrip_file(micro_config, tmp_path):
    path = micro_config.save(tmp_path / "cfg.json")
    loaded = ModelConfig.load(path)
    assert loaded == micro_config
    with pytest.raises(FileNotFoundError):
        ModelConfig.load(tmp_path / "missing.json")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_forward_backward_step(micro_config):
    device = torch.device("cuda")
    cfg = ModelConfig.from_dict({**micro_config.to_dict(), "vocab_size": 4096})
    model = TransformerLM(cfg).to(device)
    x = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    logits, loss = model(x, y)
    assert logits.device.type == "cuda"
    assert torch.isfinite(loss)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert torch.isfinite(grad_norm)
    optimizer.step()
    torch.cuda.synchronize()
    assert all(p.device.type == "cuda" for p in model.parameters())
