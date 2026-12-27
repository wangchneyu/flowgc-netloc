"""Portable equal-capacity 2D Moist-QG single-scale ablation (S=1, r_s=32, L*=8.0).

Matches the full multi-scale FlowGC-NetLoc 2D operator exactly in parameter count
(154,241 params), embedding dimension (d_emb=32), optimizer, loss, seed, and epochs (45),
using the unconditionally PSD S^1 x S^1 chordal product kernel at the GC-optimal scale L*=8.0.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D Moist-QG equal-capacity w/o MultiScale ablation (S=1, r_s=32, L*=8.0).")
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing diagnostics/outputs/ and verification/outputs/.")
    p.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/outputs/ablation_2d_s1_r32).")
    p.add_argument("--epochs", type=int, default=45, help="Training epochs (default: 45).")
    p.add_argument("--radius", type=float, default=8.0, help="Single GC-optimal chordal radius L* (default: 8.0).")
    p.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    return p.parse_args()


def build_model_2d_s1():
    import torch
    from torch import nn
    import torch.nn.functional as F
    from flowgc.features import physical_features
    from flowgc.models.flowgc_2d import GRID, LocalBlock

    class FlowGCNetLocSingleScale2D(nn.Module):
        def __init__(self, hidden: int = 64):
            super().__init__()
            self.register_buffer("feature_mean", torch.zeros(10))
            self.register_buffer("feature_std", torch.ones(10))
            self.encoder = nn.Sequential(
                LocalBlock(10, hidden), LocalBlock(hidden, hidden),
                LocalBlock(hidden, hidden), LocalBlock(hidden, hidden), LocalBlock(hidden, 64),
            )
            self.anchor = nn.Parameter(torch.zeros(2, 1, 32))
            with torch.no_grad():
                self.anchor[:, 0, 0] = 1.0
            self.alpha_res = nn.Parameter(torch.tensor(0.2))
            nn.init.zeros_(self.encoder[-1].net[0].weight)
            nn.init.zeros_(self.encoder[-1].net[0].bias)

        def features(self, xb: torch.Tensor, ens: torch.Tensor) -> torch.Tensor:
            f = physical_features(xb, ens)
            return (f - self.feature_mean[None, :, None, None]) / self.feature_std[None, :, None, None].clamp_min(1e-6)

        def forward(self, xb: torch.Tensor, ens: torch.Tensor) -> torch.Tensor:
            b = xb.shape[0]
            res = self.encoder(self.features(xb, ens)).view(b, 2, 1, 32, GRID, GRID)
            raw = self.anchor[None, ..., None, None] + self.alpha_res * res
            return F.normalize(raw.reshape(b, 2, 32, GRID, GRID), dim=2, eps=1e-8).view(b, 2, 1, 32, GRID, GRID)

    return FlowGCNetLocSingleScale2D()


def main() -> None:
    args = parse_args()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from flowgc.io_utils import atomic_save_json
    from flowgc.kernels import torus_chordal_kernel
    from flowgc.models.flowgc_2d import GRID, STATE_SIZE

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    root = args.root.resolve()
    out_dir = (args.out if args.out is not None else root / "outputs" / "ablation_2d_s1_r32").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = root / "diagnostics" / "outputs" / "moist_qg_data.pt"
    pool_path = root / "verification" / "outputs" / "loc_trainval_ens.pt"
    if not data_path.exists() or not pool_path.exists():
        raise FileNotFoundError(f"Expected {data_path} and {pool_path}. Pass --root pointing to workspace.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model = build_model_2d_s1().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 154241, f"Expected 154,241 params, got {n_params}"

    k1 = torus_chordal_kernel(GRID, args.radius, device=device)
    nodes = torch.randint(0, STATE_SIZE, (512,), device=device)
    sp = nodes % (GRID * GRID)
    g = F.normalize(torch.randn(512, 32, device=device), dim=-1)
    lam = (g @ g.T) * k1[sp[:, None], sp[None, :]]
    lam_min = float(torch.linalg.eigvalsh(0.5 * (lam + lam.T).double()).min().item())
    diag_err = float((lam.diag() - 1.0).abs().max().item())
    assert lam_min >= -1e-6 and diag_err < 1e-6, (lam_min, diag_err)

    report = {
        "ablation": "2d_wo_multiscale_s1_r32",
        "params": n_params,
        "S": 1,
        "r_s": 32,
        "radius": args.radius,
        "epochs": args.epochs,
        "seed": args.seed,
        "self_test": {"lambda_min": lam_min, "diag_error": diag_err},
    }
    atomic_save_json(report, out_dir / "config_and_selftest.json")
    print(f"[2D S=1 r_s=32] self-test PASS params={n_params} lam_min={lam_min:.3e} diag_err={diag_err:.2e}")

    data = torch.load(data_path, map_location="cpu", weights_only=True)
    pool = torch.load(pool_path, map_location="cpu", weights_only=True)
    std = data["std"].to(device)
    obs_std = (0.15 * data["dx_std"].view(2)).to(device)

    feats = []
    from flowgc.features import physical_features
    with torch.no_grad():
        for i in range(0, 400, 16):
            xb_i = pool["train"]["background"][i:i + 16].to(device)
            en_i = pool["train"]["ensemble"][i:i + 16, :8].to(device, dtype=torch.float32)
            feats.append(physical_features(xb_i, en_i))
        all_f = torch.cat(feats, dim=0)
        model.feature_mean.copy_(all_f.mean((0, 2, 3)))
        model.feature_std.copy_(all_f.std((0, 2, 3)).clamp_min(1e-6))

    def _update(xb, ens, y, mask, u):
        idx = torch.where(mask[0].reshape(-1) > 0.5)[0]
        k = ens.shape[1]
        an = ens[0].reshape(k, -1)
        an = an - an.mean(0, keepdim=True)
        hx = an[:, idx]
        pyy = hx.T @ hx / (k - 1)
        pxy = an.T @ hx / (k - 1)
        uf = u[0, :, 0].permute(0, 2, 3, 1).reshape(STATE_SIZE, 32)
        sp_all = torch.arange(STATE_SIZE, device=device) % (GRID * GRID)
        sp_idx = idx % (GRID * GRID)
        loo = (uf[idx] @ uf[idx].T) * k1[sp_idx[:, None], sp_idx[None, :]]
        lgo = (uf @ uf[idx].T) * k1[sp_all[:, None], sp_idx[None, :]]
        base = loo * pyy + torch.diag(obs_std[idx // (GRID * GRID)].square()) + 1e-6 * torch.eye(idx.numel(), device=device)
        L, info = torch.linalg.cholesky_ex(base)
        assert info.item() == 0
        w = torch.cholesky_solve(((y - xb).reshape(-1)[idx]).unsqueeze(-1), L).squeeze(-1)
        return xb + ((lgo * pxy) @ w).view_as(xb)

    def _sample_obs(tr, gen=None):
        site = torch.rand((tr.shape[0], 1, GRID, GRID), device=device, generator=gen) < 0.03
        mask = site.repeat(1, 2, 1, 1).float()
        y = tr + torch.randn(tr.shape, device=device, generator=gen) * obs_std.view(1, 2, 1, 1)
        return y, mask

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_val, best_ep = float("inf"), 0
    ckpt_path = out_dir / "2d_wo_multiscale_s1_r32.pt"
    for ep in range(args.epochs):
        model.train()
        order = torch.randperm(400).tolist()
        for start in range(0, 400, 8):
            bidx = order[start:start + 8]
            xb_b = pool["train"]["background"][bidx].to(device)
            tr_b = pool["train"]["truth"][bidx].to(device)
            p24 = pool["train"]["ensemble"][bidx].to(device, dtype=torch.float32)
            sels = torch.stack([torch.randperm(24, device=device)[:8] for _ in bidx])
            ens8 = torch.gather(p24, 1, sels[:, :, None, None, None].expand(-1, -1, 2, GRID, GRID))
            yb, mb = _sample_obs(tr_b)
            mp = mb.clone()
            mp[:, 1] = 0
            opt.zero_grad(set_to_none=True)
            u = model(xb_b, ens8)
            both = torch.cat([_update(xb_b[i:i + 1], ens8[i:i + 1], yb[i:i + 1], mb[i:i + 1], u[i:i + 1]) for i in range(len(bidx))])
            psi = torch.cat([_update(xb_b[i:i + 1], ens8[i:i + 1], yb[i:i + 1], mp[i:i + 1], u[i:i + 1]) for i in range(len(bidx))])
            eb = (both - tr_b) / std.view(1, 2, 1, 1)
            ep_ = (psi - tr_b) / std.view(1, 2, 1, 1)
            loss_b = eb.square().mean() + 0.2 * ((eb.roll(-1, -1) - eb).square().mean() + (eb.roll(-1, -2) - eb).square().mean())
            tv = (u - u.roll(-1, -1)).square().mean() + (u - u.roll(-1, -2)).square().mean()
            loss = loss_b + ep_.square().mean() + 0.01 * tv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            gv = torch.Generator(device=device).manual_seed(5041)
            vs = []
            for ix in range(60):
                xbi = pool["val"]["background"][ix:ix + 1].to(device)
                ti = pool["val"]["truth"][ix:ix + 1].to(device)
                ei = pool["val"]["ensemble"][ix:ix + 1, :8].to(device, dtype=torch.float32)
                yi, mi = _sample_obs(ti, gv)
                pi = _update(xbi, ei, yi, mi, model(xbi, ei))
                vs.append(0.5 * (((pi - ti) / std.view(1, 2, 1, 1)).square().mean((2, 3)).sum(1)).item())
            vscore = float(np.mean(vs))
        if vscore < best_val:
            best_val, best_ep = vscore, ep + 1
            torch.save({"model": model.state_dict(), "epoch": best_ep, "val_score": best_val}, ckpt_path)
        if (ep + 1) % 5 == 0 or ep == 0 or (ep + 1) == args.epochs:
            print(f"[2D S=1 r_s=32] ep={ep + 1:02d}/{args.epochs} val={vscore:.5f} best={best_val:.5f}@ep{best_ep}", flush=True)


if __name__ == "__main__":
    main()
