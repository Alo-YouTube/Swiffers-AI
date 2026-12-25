"""Thread-safe model runtime for the local backend."""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any, Dict, Generator, Optional

import torch

from core.inference import GenerationConfig, LoadedModel, load_checkpoint, stream_generate

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ModelRuntime:
    """Owns the loaded checkpoint and serializes generation/load/unload."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        device: str = "auto",
        checkpoints_dir: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root is not None else PROJECT_ROOT
        self.checkpoints_dir = (
            Path(checkpoints_dir) if checkpoints_dir is not None else self.project_root / "checkpoints"
        )
        self.device = device
        self._lock = threading.RLock()
        self._loaded: Optional[LoadedModel] = None

    # ------------------------------------------------------------- path safety
    def resolve_checkpoint(self, name: Optional[str] = None) -> Path:
        base = self.checkpoints_dir.resolve()
        if name:
            raw = Path(name)
            if raw.is_absolute() or ".." in raw.parts:
                raise ValueError("checkpoint path must be relative to the checkpoints directory")
            if raw.suffix.lower() != ".pt":
                raise ValueError("checkpoint must be a .pt file")
            candidate = (base / raw).resolve()
            if not candidate.is_relative_to(base):
                raise ValueError("checkpoint path escapes the checkpoints directory")
            if not candidate.is_file():
                raise FileNotFoundError(f"checkpoint not found: {name}")
            return candidate
        preferred = [base / "demo" / "final.pt", base / "demo" / "best.pt"]
        for candidate in preferred:
            if candidate.is_file():
                return candidate
        if base.is_dir():
            candidates = [p for p in base.rglob("*.pt") if p.is_file()]
            if candidates:
                candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                return candidates[0]
        raise FileNotFoundError("no checkpoint found under checkpoints/")

    def _display_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.project_root.resolve()).as_posix()
        except ValueError:
            return str(path)

    # ------------------------------------------------------------------ status
    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded is not None

    def status(self) -> Dict[str, Any]:
        with self._lock:
            if self._loaded is None:
                return {
                    "loaded": False,
                    "checkpoint": None,
                    "step": None,
                    "val_loss": None,
                    "device": None,
                    "params": None,
                    "vocab_size": None,
                    "max_seq_len": None,
                    "n_layers": None,
                    "d_model": None,
                    "cuda_available": torch.cuda.is_available(),
                    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    "default_checkpoint": self._default_checkpoint_name(),
                }
            info = self._loaded.info()
            info["loaded"] = True
            info["checkpoint"] = self._display_path(Path(self._loaded.checkpoint_path))
            info["cuda_available"] = torch.cuda.is_available()
            info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            info["default_checkpoint"] = self._default_checkpoint_name()
            return info

    def _default_checkpoint_name(self) -> Optional[str]:
        try:
            return self._display_path(self.resolve_checkpoint(None))
        except FileNotFoundError:
            return None

    def context_limit(self) -> Optional[int]:
        with self._lock:
            if self._loaded is None:
                return None
            return int(self._loaded.model.config.max_seq_len)

    def count_tokens(self, text: str) -> int:
        with self._lock:
            if self._loaded is None:
                raise RuntimeError("Kein Modell geladen. Bitte zuerst ein Checkpoint laden.")
            return len(self._loaded.tokenizer.encode(text, add_bos=True))

    # ------------------------------------------------------------ load/unload
    def _unload_locked(self) -> None:
        self._loaded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, checkpoint: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            try:
                path = self.resolve_checkpoint(checkpoint)
            except (ValueError, FileNotFoundError):
                raise
            loaded = load_checkpoint(path, device=self.device)
            self._unload_locked()
            self._loaded = loaded
            return self.status()

    def unload(self) -> Dict[str, Any]:
        with self._lock:
            self._unload_locked()
            return self.status()

    def try_load_default(self) -> bool:
        try:
            self.load(None)
            return True
        except (ValueError, FileNotFoundError, RuntimeError, OSError):
            return False

    # -------------------------------------------------------------- generation
    def stream_chat(self, prompt: str, config: GenerationConfig) -> Generator[Dict[str, Any], None, None]:
        with self._lock:
            if self._loaded is None:
                raise RuntimeError("Kein Modell geladen. Bitte zuerst ein Checkpoint laden.")
            yield from stream_generate(
                self._loaded.model,
                self._loaded.tokenizer,
                prompt,
                config,
                device=self._loaded.device,
            )
