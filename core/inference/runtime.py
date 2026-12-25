"""Load SWIFFERS checkpoints into a ready-to-use runtime model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from core.model import ModelConfig, TransformerLM
from core.tokenizer import BPETokenizer

CHECKPOINT_FORMAT = "swiffers-checkpoint-v1"


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")
    if requested not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device: {requested!r}")
    return torch.device(requested)


@dataclass
class LoadedModel:
    model: TransformerLM
    tokenizer: BPETokenizer
    model_config: ModelConfig
    step: int
    val_loss: Optional[float]
    checkpoint_path: str
    device: torch.device
    params: int

    def info(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "val_loss": self.val_loss,
            "checkpoint": self.checkpoint_path,
            "device": str(self.device),
            "params": self.params,
            "vocab_size": self.model_config.vocab_size,
            "max_seq_len": self.model_config.max_seq_len,
            "n_layers": self.model_config.n_layers,
            "d_model": self.model_config.d_model,
        }


def load_checkpoint(path: str | Path, device: str = "auto") -> LoadedModel:
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    dev = resolve_device(device)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"not a SWIFFERS checkpoint: {ckpt_path}")
    for key in ("model_config", "tokenizer", "model"):
        if key not in payload:
            raise ValueError(f"checkpoint missing required key: {key}")

    model_config = ModelConfig.from_dict(payload["model_config"])
    tokenizer = BPETokenizer.from_dict(payload["tokenizer"])
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            f"tokenizer vocab_size {tokenizer.vocab_size} != model vocab_size {model_config.vocab_size}"
        )
    model = TransformerLM(model_config)
    model.load_state_dict(payload["model"])
    model.to(dev)
    model.eval()
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        model_config=model_config,
        step=int(payload.get("step", 0)),
        val_loss=payload.get("val_loss", payload.get("best_val_loss")),
        checkpoint_path=str(ckpt_path),
        device=dev,
        params=model.num_parameters_exact(),
    )
