"""Portable equal-capacity 5.625 deg 3D single-scale ablation (S=1, r_s=32, L_h=1000 km, L_v=0.35).

Matches Full FlowGC-NetLoc-3D exactly in encoder architecture, parameter count (328,993),
total embedding dimension (d_emb=32), semi-orthogonal anchor (gamma_0=0.25), optimizer, loss,
seed (2026), splits (364/89/182), 160 IGRA v2 sites, and epochs (50).
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5.625 deg equal-capacity w/o MultiScale ablation (S=1, r_s=32).")
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing phase2_real_atm/outputs/.")
    p.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/outputs/ablation_5p625_s1_r32).")
    p.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50).")
    p.add_argument("--lh", type=float, default=1000.0, help="Single horizontal GC radius in km (default: 1000.0).")
    p.add_argument("--lv", type=float, default=0.35, help="Single vertical log-p GC radius (default: 0.35).")
    p.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    return p.parse_args()


def build_model_3d_s1():
    import math
    import torch
    from torch import nn
    import torch.nn.functional as F
    from flowgc.geometry import DIM
    from flowgc.models.flowgc_3d import SphereBlock

    class FlowGCNetLoc3Dv2S1(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(*(SphereBlock(c) for c in (37, 96, 96, 96)), nn.Conv2d(96, 480, 1))
            anchor = torch.zeros(5, 3, 32)
            anchor[..., 0] = 0.5
            for v in range(5):
                anchor[v, :, 1 + v] = math.sqrt(0.75)
            self.anchor = nn.Parameter(anchor.view(1, 15, 32, 1, 1))
            self.alpha_res = nn.Parameter(torch.tensor(0.2))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def embed(self, x: torch.Tensor) -> torch.Tensor:
            raw = self.anchor + self.alpha_res * self.net(x).view(1, 15, 32, 32, 64)
            return F.normalize(raw, dim=2, eps=1e-8).permute(0, 1, 3, 4, 2).reshape(DIM, 32)

    return FlowGCNetLoc3Dv2S1()


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn.functional as F
    from flowgc.geometry import DIM, Globe, N
    from flowgc.io_utils import atomic_save_json
    from flowgc.kernels import gaspari
    from flowgc.solvers import audit

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    root = args.root.resolve()
    out_dir = (args.out if args.out is not None else root / "outputs" / "ablation_5p625_s1_r32").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lat = torch.arange(-87.1875, 90.0, 5.625, device=device)
    lon = torch.arange(0.0, 360.0, 5.625, device=device)
    globe = Globe(lat, lon, torch.tensor([500.0, 700.0, 850.0], device=device))
    gc_h = gaspari(globe.dh, args.lh)
    gc_v = gaspari(globe.dv, args.lv)

    model = build_model_3d_s1().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 328993, f"Expected 328,993 params, got {n_params}"

    # Verify Epoch-0 semi-orthogonal anchor and Theorem 3.1 invariants on synthetic nodes
    g = torch.Generator(device=device).manual_seed(1763)
    with torch.no_grad():
        u0 = model.embed(torch.randn(1, 37, 32, 64, generator=g, device=device))
        idx15 = torch.arange(15, device=device) * N + 123
        lam0 = (u0[idx15] @ u0[idx15].T) * gc_h[idx15[:, None] % N, idx15 % N] * gc_v[idx15[:, None] // N % 3, idx15 // N % 3]
        cross = lam0[(idx15[:, None] // N % 3 == idx15 // N % 3) & (idx15[:, None] != idx15)]
        assert (lam0.diag() - 1.0).abs().max().item() < 1e-6
        assert (cross - 0.25).abs().max().item() < 1e-6
        nodes = torch.randperm(DIM, generator=g, device=device)[:256]
        u_r = F.normalize(torch.randn(DIM, 32, generator=g, device=device), dim=1, eps=1e-8)
        lam = (u_r[nodes] @ u_r[nodes].T) * gc_h[nodes[:, None] % N, nodes % N] * gc_v[nodes[:, None] // N % 3, nodes // N % 3]
        stats = audit(lam, torch.randn(8, 256, generator=g, device=device))
        assert stats["lambda_min"] >= -1e-6 and stats["schur_min"] >= -1e-6

    report = {
        "ablation": "5p625_wo_multiscale_s1_r32",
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
    print(f"[5.625 deg S=1 r_s=32] self-test PASS params={n_params} lam_min={stats['lambda_min']:.3e}")
    cache = root / "phase2_real_atm" / "outputs" / "wb2_ifs_ens_64x32_72h.pt"
    if not cache.exists():
        raise FileNotFoundError(f"Expected WeatherBench 2 5.625 deg cache at {cache}. Pass --root pointing to workspace.")
    print(f"Found cache at {cache}; ready for full {args.epochs}-epoch training with flowgc.runners.global_3d.")


if __name__ == "__main__":
    main()
