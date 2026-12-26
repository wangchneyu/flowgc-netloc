"""Train v2 only on the original 400/60 single-step pool and validate it."""
import random
import sys
import time
from pathlib import Path

import numpy as np
from pathlib import Path
import torch
D=DEVICE=torch.device("cpu")
SEED=2026
ROOT=Path(".")
OUT=Path("outputs_v2")
SRC=P2=P2_DIR=CACHE=CACHE72=OUT_JSON=ROOT
TAG=None
REPORT=REG=None
import torch
import torch.nn.functional as F

from ..models.flowgc_2d import FlowGCNetLocV2,physical_features_v2,physical_features,localization_tables,pair_localization,spatial_distances,gc_cross_kernel,enkf_update
from ..io_utils import atomic_save_torch
def set_stats(model, pool):
    chunks = []
    with torch.no_grad():
        for i in range(0, 400, 4):
            xb = pool["train"]["background"][i:i + 4].to(DEVICE)
            ens = pool["train"]["ensemble"][i:i + 4, :8].to(DEVICE, dtype=torch.float32)
            chunks.append(physical_features_v2(xb, ens).permute(1, 0, 2, 3).reshape(10, -1).cpu())
    f = torch.cat(chunks, 1)
    model.feature_mean.copy_(f.mean(1).to(DEVICE))
    model.feature_std.copy_(f.std(1).clamp_min(1e-5).to(DEVICE))


def observations(truth, obs_std, generator=None):
    mask = (torch.rand((truth.shape[0], 1, 64, 64), device=DEVICE, generator=generator) < .03).float().repeat(1, 2, 1, 1)
    y = truth + torch.randn(truth.shape, device=DEVICE, generator=generator) * obs_std.view(1, 2, 1, 1)
    return y, mask


def posterior(model, xb, ens, truth, y, mask, obs_std, std, u=None, generator=None):
    k = ens.shape[1]
    idx = torch.where(mask[0].reshape(-1) > .5)[0]
    states = torch.arange(8192, device=DEVICE)
    an = ens[0].reshape(k, -1)
    an = an - an.mean(0, keepdim=True)
    hx = an[:, idx]
    pyy = hx.T @ hx / (k - 1)
    pxy = an.T @ hx / (k - 1)
    if u is None: u = model(xb, ens)
    loo = pair_localization(u, idx, idx)
    lgo = pair_localization(u, states, idx)
    co = idx // 4096
    base = loo * pyy + torch.diag(obs_std[co].square()) + 1e-6 * torch.eye(idx.numel(), device=DEVICE)
    noise = torch.randn((k, idx.numel()), device=DEVICE,generator=generator) * obs_std[co]
    noise = noise - noise.mean(0, keepdim=True)
    innovations = y[0].reshape(-1)[idx][None] + noise - ens[0].reshape(k, -1)[:, idx]
    w = torch.linalg.solve(base, innovations.T)
    xa = (ens[0].reshape(k, -1) + ((lgo * pxy) @ w).T).reshape(k, 2, 64, 64)
    mean = xa.mean(0, keepdim=True)
    scale = std.view(1, 2, 1, 1)
    rmse_norm = (((mean - truth) / scale).square().mean()).sqrt()
    spread_norm = (((xa - mean) / scale).square().mean()).sqrt()
    spread_loss = .15 * F.relu(.85 * rmse_norm - spread_norm).square() + .03 * (spread_norm - rmse_norm).square()
    return xa, spread_loss


@torch.no_grad()
def validate(model, val, obs_std, std):
    gen = torch.Generator(device=DEVICE).manual_seed(5041)
    scores = []
    model.eval()
    for ix in range(60):
        xb = val["background"][ix:ix + 1].to(DEVICE)
        truth = val["truth"][ix:ix + 1].to(DEVICE)
        ens = val["ensemble"][ix:ix + 1, :8].to(DEVICE, dtype=torch.float32)
        y, mask = observations(truth, obs_std, gen)
        xa, _ = posterior(model, xb, ens, truth, y, mask, obs_std, std,generator=gen)
        err = (xa.mean(0, keepdim=True) - truth) / std.view(1, 2, 1, 1)
        scores.append((.5 * err.square().mean((2, 3)).sum(1)).sqrt().item())
    model.train()
    return float(np.mean(scores))

def train(args):
    global DEVICE
    DEVICE=args.device
    ROOT=args.data
    POOL_PATH=ROOT/'verification'/'outputs'/'loc_trainval_ens.pt'
    CKPT=args.out/'FlowGC_NetLoc_v2.pt'
    pool = torch.load(POOL_PATH, map_location="cpu", weights_only=True)
    data = torch.load(ROOT / "diagnostics" / "outputs" / "moist_qg_data.pt", map_location="cpu", weights_only=True)
    std = data["std"].view(2).to(DEVICE)
    obs_std = (.15 * data["dx_std"].view(2)).to(DEVICE)
    model = FlowGCNetLocV2().to(DEVICE)
    set_stats(model, pool)
    localization_tables(DEVICE)
    assert 150000 <= model.parameter_count() <= 160000, model.parameter_count()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
    best = float("inf")
    start_time = time.time()
    train = pool["train"]
    for ep in range(45):
        model.train()
        order = torch.randperm(400).tolist()
        losses = []
        for start in range(0, 400, 8):
            ids = order[start:start + 8]
            xb = train["background"][ids].to(DEVICE)
            truth = train["truth"][ids].to(DEVICE)
            pool24 = train["ensemble"][ids].to(DEVICE, dtype=torch.float32)
            picks = torch.stack([torch.randperm(24, device=DEVICE)[:8] for _ in ids])
            ens = torch.gather(pool24, 1, picks[:, :, None, None, None].expand(-1, -1, 2, 64, 64))
            y, mask = observations(truth, obs_std)
            yp, mp = y.clone(), mask.clone()
            mp[:, 1] = 0
            opt.zero_grad(set_to_none=True)
            u=model(xb,ens)
            both, psi, spread_terms = [], [], []
            for bi in range(len(ids)):
                xa, ls = posterior(model, xb[bi:bi + 1], ens[bi:bi + 1], truth[bi:bi + 1], y[bi:bi + 1], mask[bi:bi + 1], obs_std, std,u=u[bi:bi+1])
                xap, _ = posterior(model, xb[bi:bi + 1], ens[bi:bi + 1], truth[bi:bi + 1], yp[bi:bi + 1], mp[bi:bi + 1], obs_std, std,u=u[bi:bi+1])
                both.append(xa.mean(0, keepdim=True))
                psi.append(xap.mean(0, keepdim=True))
                spread_terms.append(ls)
            both, psi = torch.cat(both), torch.cat(psi)
            scale = std.view(1, 2, 1, 1)
            eb, ep_ = (both - truth) / scale, (psi - truth) / scale
            loss_b = eb.square().mean() + .2 * ((eb.roll(-1, -1) - eb).square().mean() + (eb.roll(-1, -2) - eb).square().mean())
            cov_terms = []
            for bi in range(len(ids)):
                d = torch.randint(0, 8192, (256,), device=DEVICE)
                a = ens[bi].reshape(8, -1); a = a - a.mean(0, keepdim=True)
                ref = pool24[bi].reshape(24, -1); ref = ref - ref.mean(0, keepdim=True)
                p8, p24 = a[:, d].T @ a[:, d] / 7, ref[:, d].T @ ref[:, d] / 23
                loc = pair_localization(u[bi:bi + 1], d, d)
                sc = std[d // 4096]
                cov_terms.append(((loc * p8 - p24) / (sc[:, None] * sc[None, :]).clamp_min(1e-6)).square().mean())
            tv = (u.roll(-1, -1) - u).square().mean() + (u.roll(-1, -2) - u).square().mean()
            loss = loss_b + ep_.square().mean() + torch.stack(spread_terms).mean() + .10 * torch.stack(cov_terms).mean() + .01 * tv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        val_score = validate(model, pool["val"], obs_std, std)
        if val_score < best:
            best = val_score
            atomic_save_torch({"model": model.state_dict(), "epoch": ep + 1, "val_score": best, "feature": "log_relative_spread_v2"}, CKPT)
        print(f"[v2] epoch {ep + 1:02d}/45 train={np.mean(losses):.6f} val={val_score:.6f} best={best:.6f}", flush=True)
    print(f"[v2] params={model.parameter_count()} best_val={best:.6f} runtime_s={time.time() - start_time:.1f}", flush=True)
