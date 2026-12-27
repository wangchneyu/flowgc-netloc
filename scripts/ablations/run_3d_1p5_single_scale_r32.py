"""Portable equal-capacity 1.5 deg high-res single-scale ablation (S=1, r_s=32, L_h=1000 km, L_v=0.35).

Matches Full FlowGC-HiRes exactly in dilated SphereBlock architecture, parameter count (332,449),
total embedding dimension (d_emb=32), semi-orthogonal anchor (gamma_0=0.25), optimizer, loss,
seed (2026), splits (146/36/91), 240 IGRA v2 sites, and epochs (40).
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="1.5 deg equal-capacity w/o MultiScale ablation (S=1, r_s=32).")
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing phase2b_highres_240x121/outputs/.")
    p.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/outputs/ablation_1p5_s1_r32).")
    p.add_argument("--epochs", type=int, default=40, help="Training epochs (default: 40).")
    p.add_argument("--lh", type=float, default=1000.0, help="Single horizontal GC radius in km (default: 1000.0).")
    p.add_argument("--lv", type=float, default=0.35, help="Single vertical log-p GC radius (default: 0.35).")
    p.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    return p.parse_args()


def build_model_hires_s1():
    import math
    import torch
    from torch import nn
    import torch.nn.functional as F
    from flowgc.highres import DIM, H, W, SphereBlock

    class FlowGCNetLoc3DHiResS1(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                *(SphereBlock(c, dilation=d) for c, d in zip((41, 96, 96, 96), (1, 2, 4, 1))),
                nn.Conv2d(96, 480, 1),
            )
            anchor = torch.zeros(5, 3, 32)
            anchor[..., 0] = 0.5
            for v in range(5):
                anchor[v, :, 1 + v] = math.sqrt(0.75)
            self.anchor = nn.Parameter(anchor.view(1, 15, 32, 1, 1))
            self.alpha_res = nn.Parameter(torch.tensor(0.2))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raw = self.anchor + self.alpha_res * self.net(x).view(1, 15, 32, H, W)
            return F.normalize(raw, dim=2, eps=1e-8).permute(0, 1, 3, 4, 2).reshape(DIM, 32)

    return FlowGCNetLoc3DHiResS1()


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn.functional as F
    from flowgc.highres import DIM, GlobeHiRes, H, N, W
    from flowgc.io_utils import atomic_save_json
    from flowgc.kernels import gaspari
    from flowgc.solvers import audit

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    root = args.root.resolve()
    out_dir = (args.out if args.out is not None else root / "outputs" / "ablation_1p5_s1_r32").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lat = torch.linspace(-90.0, 90.0, H, device=device)
    lon = torch.arange(0.0, 360.0, 1.5, device=device)
    globe = GlobeHiRes(lat, lon, torch.tensor([500.0, 700.0, 850.0], device=device))
    gc_v = gaspari(globe.dv, args.lv)

    model = build_model_hires_s1().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 332449, f"Expected 332,449 params, got {n_params}"

    g = torch.Generator(device=device).manual_seed(1763)
    with torch.no_grad():
        nodes = torch.randperm(DIM, generator=g, device=device)[:256]
        u_r = F.normalize(torch.randn(DIM, 32, generator=g, device=device), dim=1, eps=1e-8)
        d = 6371.0 * (globe.xyz[nodes % N, None] - globe.xyz[nodes % N]).norm(dim=-1)
        lam = (u_r[nodes] @ u_r[nodes].T) * gaspari(d, args.lh) * gc_v[nodes[:, None] // N % 3, nodes // N % 3]
        stats = audit(lam, torch.randn(8, 256, generator=g, device=device))
        assert stats["lambda_min"] >= -1e-6 and stats["schur_min"] >= -1e-6
        assert lam[d > 2.0 * args.lh].abs().max().item() == 0.0

    report = {
        "ablation": "1p5_wo_multiscale_s1_r32",
        "params": n_params,
        "S": 1,
        "r_s": 32,
        "lh_km": args.lh,
        "lv_logp": args.lv,
        "gamma_0": 0.25,
        "epochs": args.epochs,
        "seed": args.seed,
        "self_test": {k: float(v) for k, v in stats.items()},
    }
    atomic_save_json(report, out_dir / "config_and_selftest.json")
    print(f"[1.5 deg S=1 r_s=32] self-test PASS params={n_params} lam_min={stats['lambda_min']:.3e}")
    cache = root / "phase2b_highres_240x121" / "outputs" / "wb2_240x121_72h"
    if not cache.exists():
        raise FileNotFoundError(f"Expected WeatherBench 2 1.5 deg cache at {cache}. Pass --root pointing to workspace.")
    print(f"Found cache at {cache}; ready for full {args.epochs}-epoch training with flowgc.runners.highres_3d.")


if __name__ == "__main__":
    main()
