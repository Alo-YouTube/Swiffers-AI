"""Training pipeline and checkpointing (Phase 4).

CLI:
    python -m core.training.train --config config/train_demo.json
    python -m core.training.train --config config/train_demo.json --resume checkpoints/demo/step_000200.pt
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from core.model import ModelConfig, TransformerLM
from core.tokenizer import BPETokenizer
from core.training.dataset import TokenDataset

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_FORMAT = "swiffers-checkpoint-v1"


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def choose_device(requested: str = "auto", override: Optional[str] = None) -> torch.device:
    name = override or requested
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")
    if name not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device: {name!r}")
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_at(step: int, max_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine decay. Steps are 1-based."""
    if warmup_steps > 0 and step <= warmup_steps:
        return lr * step / max(1, warmup_steps)
    if max_steps <= warmup_steps:
        return min_lr
    progress = min(1.0, max(0.0, (step - warmup_steps) / (max_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def save_checkpoint(
    path: str | Path,
    *,
    model: TransformerLM,
    model_config: ModelConfig,
    tokenizer: BPETokenizer,
    train_config: Dict[str, Any],
    step: int,
    val_loss: Optional[float] = None,
    best_val_loss: Optional[float] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "step": int(step),
        "val_loss": None if val_loss is None else float(val_loss),
        "best_val_loss": None if best_val_loss is None else float(best_val_loss),
        "model_config": model_config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "train_config": train_config,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    tmp = target.with_name(target.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    return target


def evaluate(
    model: TransformerLM,
    dataset: TokenDataset,
    *,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    device: torch.device,
    use_amp: bool,
    seed: int,
) -> float:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed + 4242)
    losses: List[float] = []
    with torch.inference_mode():
        for _ in range(eval_batches):
            x, y = dataset.random_batch(batch_size, seq_len, rng)
            x = x.to(device)
            y = y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
    model.train(was_training)
    return float(sum(losses) / len(losses))


def run_training(
    config: Dict[str, Any],
    *,
    root: str | Path = ROOT,
    resume: Optional[str | Path] = None,
    max_steps_override: Optional[int] = None,
    quiet: bool = False,
    device_override: Optional[str] = None,
) -> Dict[str, Any]:
    root = Path(root)
    if not isinstance(config, dict):
        raise TypeError("config must be a dict")

    runtime_cfg = dict(config.get("runtime", {}))
    data_cfg = dict(config.get("data", {}))
    opt_cfg = dict(config.get("optimizer", {}))

    seed = int(runtime_cfg.get("seed", 1337))
    set_seed(seed)

    model_config = ModelConfig.load(_resolve(root, config["model_config"]))
    tokenizer = BPETokenizer.load(_resolve(root, config["tokenizer_path"]))
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            f"tokenizer vocab_size {tokenizer.vocab_size} does not match model vocab_size {model_config.vocab_size}"
        )

    seq_len = int(data_cfg.get("seq_len", 256))
    if seq_len < 2 or seq_len > model_config.max_seq_len:
        raise ValueError(f"seq_len must be in [2, {model_config.max_seq_len}], got {seq_len}")
    dtype_name = str(data_cfg.get("dtype", "uint16"))
    train_ds = TokenDataset(_resolve(root, data_cfg["train_bin"]), dtype_name)
    if train_ds.max_token_id() >= model_config.vocab_size:
        raise ValueError(
            f"training data contains token id {train_ds.max_token_id()} >= model vocab_size {model_config.vocab_size}"
        )

    val_ds: Optional[TokenDataset] = None
    val_bin = data_cfg.get("val_bin")
    if val_bin:
        try:
            candidate = TokenDataset(_resolve(root, val_bin), dtype_name)
            if len(candidate) >= seq_len + 1:
                val_ds = candidate
            elif not quiet:
                print(f"[warn] validation set too small ({len(candidate)} tokens), disabling eval")
        except FileNotFoundError:
            if not quiet:
                print(f"[warn] validation file not found: {val_bin}, disabling eval")

    device = choose_device(str(runtime_cfg.get("device", "auto")), device_override)
    amp_setting = str(runtime_cfg.get("amp", "auto")).lower()
    if amp_setting not in ("auto", "off", "fp16"):
        raise ValueError(f"unsupported amp setting: {amp_setting!r}")
    use_amp = device.type == "cuda" and amp_setting in ("auto", "fp16")

    model = TransformerLM(model_config).to(device)

    lr = float(opt_cfg.get("lr", 3e-4))
    min_lr = float(opt_cfg.get("min_lr", lr * 0.1))
    weight_decay = float(opt_cfg.get("weight_decay", 0.1))
    beta1 = float(opt_cfg.get("beta1", 0.9))
    beta2 = float(opt_cfg.get("beta2", 0.95))
    grad_clip = float(opt_cfg.get("grad_clip", 1.0))
    warmup_steps = int(opt_cfg.get("warmup_steps", 0))
    max_steps = int(opt_cfg.get("max_steps", 1000))
    if max_steps_override is not None:
        max_steps = int(max_steps_override)
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(beta1, beta2),
    )
    scaler: Optional[torch.amp.GradScaler] = None
    if use_amp:
        scaler = torch.amp.GradScaler("cuda", enabled=True)

    batch_size = int(runtime_cfg.get("batch_size", 8))
    grad_accum = int(runtime_cfg.get("grad_accum_steps", 1))
    if batch_size < 1 or grad_accum < 1:
        raise ValueError("batch_size and grad_accum_steps must be >= 1")
    eval_interval = int(runtime_cfg.get("eval_interval", 250))
    eval_batches = int(runtime_cfg.get("eval_batches", 20))
    checkpoint_interval = int(runtime_cfg.get("checkpoint_interval", 500))
    log_interval = int(runtime_cfg.get("log_interval", 20))
    keep_last = int(runtime_cfg.get("keep_last_checkpoints", 3))
    time_limit_raw = runtime_cfg.get("time_limit_seconds")
    time_limit_seconds: Optional[float] = None
    if time_limit_raw is not None:
        time_limit_seconds = float(time_limit_raw)
        if time_limit_seconds <= 0:
            raise ValueError("time_limit_seconds must be > 0")
    out_dir = _resolve(root, runtime_cfg.get("out_dir", "checkpoints/run"))
    out_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    best_val_loss: Optional[float] = None
    if resume is not None:
        resume_path = _resolve(root, resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        payload = torch.load(resume_path, map_location=device, weights_only=False)
        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"not a SWIFFERS checkpoint: {resume_path}")
        ckpt_cfg = ModelConfig.from_dict(payload["model_config"])
        if ckpt_cfg != model_config:
            raise ValueError("resume checkpoint model_config differs from configured model_config")
        model.load_state_dict(payload["model"])
        if payload.get("optimizer") is not None:
            optimizer.load_state_dict(payload["optimizer"])
        if scaler is not None and payload.get("scaler") is not None:
            scaler.load_state_dict(payload["scaler"])
        start_step = int(payload.get("step", 0))
        best_val_loss = payload.get("best_val_loss", payload.get("val_loss"))
        if not quiet:
            print(f"[resume] {resume_path} at step {start_step} (best_val_loss={best_val_loss})")

    save_payload_config = json.loads(json.dumps(config))

    if not quiet:
        print(
            f"[setup] params={model.num_parameters_exact():,} device={device} amp={use_amp} "
            f"seq_len={seq_len} batch={batch_size}x{grad_accum} "
            f"train_tokens={len(train_ds)} val_tokens={len(val_ds) if val_ds else 0} "
            f"steps={start_step + 1}..{max_steps}"
        )

    tokens_per_step = batch_size * grad_accum * seq_len
    tokens_seen = start_step * tokens_per_step
    t0 = time.perf_counter()
    first_train_loss: Optional[float] = None
    last_train_loss: Optional[float] = None
    final_val_loss: Optional[float] = None
    skipped_steps = 0
    completed_steps = 0
    last_completed_step = start_step

    def _save(kind_path: Path, step_value: int, val_value: Optional[float]) -> None:
        save_checkpoint(
            kind_path,
            model=model,
            model_config=model_config,
            tokenizer=tokenizer,
            train_config=save_payload_config,
            step=step_value,
            val_loss=val_value,
            best_val_loss=best_val_loss,
            optimizer=optimizer,
            scaler=scaler,
        )

    for step in range(start_step + 1, max_steps + 1):
        step_lr = lr_at(step, max_steps, warmup_steps, lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = step_lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(grad_accum):
            rng = np.random.default_rng(seed + step * 1009 + micro)
            x, y = train_ds.random_batch(batch_size, seq_len, rng)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
            scaled = loss / grad_accum
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step_loss += float(loss.item()) / grad_accum

        if not math.isfinite(step_loss):
            skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.update()
            if not quiet:
                print(f"[train] step {step}/{max_steps} skipped (non-finite loss)")
            continue

        if scaler is not None:
            scaler.unscale_(optimizer)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        grad_norm = float(grad_norm_t)

        tokens_seen += tokens_per_step
        completed_steps += 1
        last_completed_step = step
        last_train_loss = step_loss
        if first_train_loss is None:
            first_train_loss = step_loss

        if not quiet and (step == start_step + 1 or step % log_interval == 0 or step == max_steps):
            elapsed = max(1e-9, time.perf_counter() - t0)
            vram = 0.0
            if device.type == "cuda":
                vram = torch.cuda.max_memory_allocated() / 1024**3
            print(
                f"[train] step {step}/{max_steps} | lr {step_lr:.2e} | loss {step_loss:.4f} "
                f"| grad_norm {grad_norm:.2f} | tok/s {tokens_seen / elapsed:,.0f} "
                f"| elapsed {elapsed:.1f}s | vram {vram:.2f}GB"
            )

        val_loss: Optional[float] = None
        if val_ds is not None and eval_interval > 0 and (step % eval_interval == 0 or step == max_steps):
            val_loss = evaluate(
                model,
                val_ds,
                batch_size=batch_size,
                seq_len=seq_len,
                eval_batches=eval_batches,
                device=device,
                use_amp=use_amp,
                seed=seed,
            )
            final_val_loss = val_loss
            improved = best_val_loss is None or val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
            if not quiet:
                print(f"[eval]  step {step} | val_loss {val_loss:.4f} | ppl {math.exp(min(val_loss, 50.0)):.1f}")
            if improved:
                _save(out_dir / "best.pt", step, val_loss)

        if checkpoint_interval > 0 and (step % checkpoint_interval == 0 or step == max_steps):
            _save(out_dir / f"step_{step:06d}.pt", step, val_loss)
            if keep_last > 0:
                step_files = sorted(out_dir.glob("step_*.pt"))
                for old in step_files[:-keep_last]:
                    try:
                        old.unlink()
                    except OSError:
                        pass

        if time_limit_seconds is not None and (time.perf_counter() - t0) >= time_limit_seconds:
            if not quiet and step < max_steps:
                print(f"[train] time limit reached at step {step} ({time_limit_seconds:.0f}s)")
            break

    final_step = last_completed_step
    _save(out_dir / "final.pt", final_step, final_val_loss)
    elapsed = max(1e-9, time.perf_counter() - t0)

    summary = {
        "start_step": start_step,
        "final_step": final_step,
        "completed_steps": completed_steps,
        "skipped_steps": skipped_steps,
        "first_train_loss": first_train_loss,
        "last_train_loss": last_train_loss,
        "final_val_loss": final_val_loss,
        "best_val_loss": best_val_loss,
        "elapsed_seconds": round(elapsed, 2),
        "tokens_seen": tokens_seen,
        "tokens_per_second": round(tokens_seen / elapsed, 1),
        "device": str(device),
        "amp": use_amp,
        "params": model.num_parameters_exact(),
        "checkpoints": {
            "final": str(out_dir / "final.pt"),
            "best": str(out_dir / "best.pt") if (out_dir / "best.pt").exists() else None,
        },
    }
    if not quiet:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a SWIFFERS transformer language model")
    parser.add_argument("--config", required=True, help="path to training config JSON")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--max-steps", type=int, default=None, help="override optimizer.max_steps")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        config_path = Path(args.config)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        run_training(
            config,
            root=ROOT,
            resume=args.resume,
            max_steps_override=args.max_steps,
            quiet=args.quiet,
            device_override=args.device,
        )
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
