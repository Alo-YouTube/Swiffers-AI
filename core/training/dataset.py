"""Memmap-backed token dataset producing random (input, target) windows."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch

ALLOWED_DTYPES = {"uint16": np.uint16, "uint32": np.uint32}


class TokenDataset:
    def __init__(self, path: str | Path, dtype: str = "uint16") -> None:
        if dtype not in ALLOWED_DTYPES:
            raise ValueError(f"unsupported dtype {dtype!r}; use one of {sorted(ALLOWED_DTYPES)}")
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"token file not found: {self.path}")
        self.dtype = np.dtype(ALLOWED_DTYPES[dtype])
        self.data = np.memmap(self.path, dtype=self.dtype, mode="r")
        if self.data.ndim != 1:
            raise ValueError(f"token file must be one-dimensional, got shape {self.data.shape}")

    def __len__(self) -> int:
        return int(self.data.size)

    def max_token_id(self) -> int:
        if self.data.size == 0:
            raise ValueError("token dataset is empty")
        return int(self.data.max())

    def random_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if self.data.size < seq_len + 1:
            raise ValueError(
                f"dataset too small: {self.data.size} tokens, need at least {seq_len + 1} for seq_len {seq_len}"
            )
        max_start = self.data.size - seq_len
        starts = rng.integers(0, max_start, size=batch_size)
        x = np.empty((batch_size, seq_len), dtype=np.int64)
        y = np.empty((batch_size, seq_len), dtype=np.int64)
        for row, start in enumerate(starts):
            s = int(start)
            x[row] = self.data[s : s + seq_len]
            y[row] = self.data[s + 1 : s + seq_len + 1]
        return torch.from_numpy(x), torch.from_numpy(y)
