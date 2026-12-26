"""Runtime determinism, TF32=0 guards, and safe output directory helpers."""
from __future__ import annotations

import random
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def bootstrap(seed: int = 2026, device: str | torch.device = "cpu") -> torch.device:
    """Disable TF32, enforce highest FP32 matmul precision, and seed all RNGs."""
    sys.dont_write_bytecode = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev.index or 0)
        torch.cuda.manual_seed_all(seed)
    return dev


def output_dir(path: str | Path, data: str | Path = ROOT) -> Path:
    """Create and return a dedicated output directory distinct from the source/data root."""
    out = Path(path).resolve()
    for base in (ROOT.resolve(), Path(data).resolve()):
        if out == base:
            raise ValueError(f"Refusing to write directly into root directory {out}")
    out.mkdir(exist_ok=True, parents=True)
    return out
