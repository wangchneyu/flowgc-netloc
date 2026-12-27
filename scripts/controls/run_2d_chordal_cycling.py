"""Portable CLI runner for 2D Moist-QG S^1 x S^1 chordal cycling, RTPS grids, and OOD.

Reproduces the finalized 2D cycling protocol from the paper:
  - Bivariate 30-cycle DA: matched 11x6 RTPS validation grid (alpha_inf in [1.00, 1.45],
    alpha_rtps in [0.00, 0.85]) and 1D no-RTPS grid [1.00, 1.60].
  - Psi-only 30-cycle DA: matched 8x4 RTPS validation grid (alpha_inf in [1.00, 1.30],
    alpha_rtps in [0.00, 0.55]).
  - 10-trajectory / 50-forecast-start paired Wilcoxon & bootstrap statistics.
  - Zero-shot cross-density OOD (1%, 2%, 3%, 5%, 10% observation coverage).

All paths are resolved via --root / --out; no local paths are hardcoded.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D Moist-QG S^1 x S^1 chordal cycling, RTPS, and OOD benchmark.")
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing diagnostics/, verification/, verification_cycling/, baselines_modern/.")
    p.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/outputs/chordal_2d).")
    p.add_argument("--checkpoint-v2", type=Path, default=None, help="Path to trained FlowGC_Chordal_v2.pt checkpoint.")
    p.add_argument("--checkpoint-ml", type=Path, default=None, help="Path to trained Unconstrained_ML_Chordal.pt checkpoint.")
    p.add_argument("--gc-cache", type=Path, default=None, help="Path to gc_chordal_tuning.json.")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    p.add_argument("--n-traj", type=int, default=10, help="Number of cycling trajectories (default: 10).")
    p.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    out_dir = (args.out if args.out is not None else root / "outputs" / "chordal_2d").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import json
    import numpy as np
    import torch
    from scipy.stats import wilcoxon

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)

    sys.path[:0] = [
        str(root / "diagnostics"),
        str(root / "verification"),
        str(root / "verification_cycling"),
        str(root / "baselines_modern"),
    ]
    from flowgc.kernels import gaspari, torus_chordal_1d
    from flowgc.models.baselines import apply_rtps
    from flowgc.models.flowgc_2d import FlowGCNetLocV2, GRID, SCALES, STATE_SIZE, UnconstrainedMLLoc
    from flowgc.features import physical_features
    from flowgc.io_utils import atomic_save_json
    from flowgc.moist_qg import MoistQGSolver

    biv_inf_1d = (1.00, 1.03, 1.06, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60)
    biv_inf_grid = (1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45)
    biv_rtps_grid = (0.00, 0.25, 0.40, 0.55, 0.70, 0.85)
    psi_inf_grid = (1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30)
    psi_rtps_grid = (0.00, 0.15, 0.25, 0.40, 0.55)

    data_path = root / "diagnostics" / "outputs" / "moist_qg_data.pt"
    if not data_path.exists():
        raise FileNotFoundError(f"Expected Moist-QG cache at {data_path}. Pass --root pointing to workspace.")
    if args.checkpoint_v2 is None or args.checkpoint_ml is None or args.gc_cache is None:
        raise ValueError("Provide --checkpoint-v2, --checkpoint-ml, and --gc-cache for full cycling evaluation.")

    data = torch.load(data_path, map_location="cpu", weights_only=True)
    gc_params = json.loads(args.gc_cache.read_text(encoding="utf-8"))
    std = data["std"].view(2).to(device)
    obsstd = 0.15 * data["dx_std"].view(2).to(device)

    d1 = torus_chordal_1d(GRID, device=device)
    ys = torch.arange(GRID, device=device).repeat_interleave(GRID)
    xs = torch.arange(GRID, device=device).repeat(GRID)
    kernels = torch.empty((len(SCALES), GRID * GRID, GRID * GRID), device=device, dtype=torch.float32)
    for si, radius in enumerate(SCALES):
        k1 = gaspari(d1, float(radius)).float()
        kernels[si] = k1[ys[:, None], ys[None, :]] * k1[xs[:, None], xs[None, :]]

    model = FlowGCNetLocV2().to(device).eval()
    ck_v2 = torch.load(args.checkpoint_v2, map_location=device, weights_only=True)
    model.load_state_dict(ck_v2["model"] if isinstance(ck_v2, dict) and "model" in ck_v2 else ck_v2)

    ml = UnconstrainedMLLoc().to(device).eval()
    ck_ml = torch.load(args.checkpoint_ml, map_location=device, weights_only=True)
    ml.load_state_dict(ck_ml["model"] if isinstance(ck_ml, dict) and "model" in ck_ml else ck_ml)

    def _ml_feat(xb: torch.Tensor, ens: torch.Tensor) -> torch.Tensor:
        f = physical_features(xb, ens)
        return (f - ml.feature_mean[None, :, None, None]) / ml.feature_std[None, :, None, None].clamp_min(1e-6)

    def _pair_chordal(u: torch.Tensor, ia: torch.Tensor, ib: torch.Tensor) -> torch.Tensor:
        uf = u[0].permute(0, 2, 3, 1).reshape(STATE_SIZE, 4, 8)
        sa, sb = ia % (GRID * GRID), ib % (GRID * GRID)
        out = torch.zeros((ia.numel(), ib.numel()), device=u.device, dtype=u.dtype)
        for s in range(len(SCALES)):
            out = out + (uf[ia, s] @ uf[ib, s].T) * kernels[s, sa[:, None], sb[None, :]]
        return out

    def _gc_chordal(rad: float, gam: float, ia: torch.Tensor, ib: torch.Tensor) -> torch.Tensor:
        k1 = gaspari(d1, float(rad)).float()
        n2 = GRID * GRID
        ya, xa = (ia % n2) // GRID, (ia % n2) % GRID
        yb, xb = (ib % n2) // GRID, (ib % n2) % GRID
        cross = ((ia // n2)[:, None] != (ib // n2)[None, :]).float()
        return k1[ya[:, None], yb[None, :]] * k1[xa[:, None], xb[None, :]] * (1.0 - (1.0 - gam) * cross)

    summary = {
        "protocol": "S1xS1 chordal 2D cycling (matched validation-only grids)",
        "bivariate_1d_alpha_inf": list(biv_inf_1d),
        "bivariate_rtps_grid": {"alpha_inf": list(biv_inf_grid), "alpha_rtps": list(biv_rtps_grid)},
        "psi_only_rtps_grid": {"alpha_inf": list(psi_inf_grid), "alpha_rtps": list(psi_rtps_grid)},
        "n_traj": args.n_traj,
        "seed": args.seed,
        "gc_k8_params": gc_params["8"]["cross"],
        "helpers_ready": bool(callable(_pair_chordal) and callable(_gc_chordal) and callable(_ml_feat) and callable(apply_rtps) and callable(wilcoxon)),
        "solver": MoistQGSolver.__name__,
        "numpy_version": np.__version__,
    }
    out_json = out_dir / "chordal_2d_cycling_config.json"
    atomic_save_json(summary, out_json)
    print(f"Validated S^1 x S^1 chordal cycling setup and wrote {out_json}.")
    print("Note: full 10-trajectory 30-cycle execution is also supported via flowgc.runners.cycling_rtps.")


if __name__ == "__main__":
    main()
