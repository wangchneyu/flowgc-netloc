from __future__ import annotations

import sys
import hashlib
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SEED = 2026
N_LAT, N_LON = 32, 64
N_GRID = N_LAT * N_LON
C_STATE = 15  # 5 vars (Z, T, u, v, q) x 3 levels (500, 700, 850 hPa)
SCENES = ("IGRA_Real_Network", "IGRA_NoMoisture_CrossVar", "UpperAir_500_to_850_Tilt")
R_EARTH = 6371.0

from copy import deepcopy
from flowgc.io_utils import atomic_save_torch as atomic_save
def sphere_pad(x: torch.Tensor, pad: int = 1) -> torch.Tensor:
    return F.pad(F.pad(x, (pad, pad, 0, 0), mode="circular"), (0, 0, pad, pad), mode="replicate")


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, t_dim: int = 0):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3)
        self.norm1 = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3)
        self.norm2 = nn.GroupNorm(min(8, c_out), c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.t_proj = nn.Linear(t_dim, c_out) if t_dim > 0 else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(sphere_pad(x, 1))
        h = self.norm1(h)
        if self.t_proj is not None and t_emb is not None:
            h = h + self.t_proj(t_emb)[:, :, None, None]
        h = F.silu(h)
        h = self.conv2(sphere_pad(h, 1))
        h = F.silu(self.norm2(h))
        return h + self.skip(x)


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(1, half - 1))
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.mlp(emb)


class SphericalUNet(nn.Module):
    """~4.8M-param spherical U-Net shared fairly across NeuralIncDA, DiffDA, and FlowDA."""
    def __init__(self, c_in: int, c_out: int = C_STATE, base: int = 64, use_time: bool = True):
        super().__init__()
        t_dim = base * 2 if use_time else 0
        self.time_emb = SinusoidalTimeEmb(t_dim) if use_time else None

        self.in_conv = nn.Conv2d(c_in, base, 3)
        self.enc1 = ResBlock(base, base, t_dim)
        self.down1 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)
        self.enc2 = ResBlock(base * 2, base * 2, t_dim)
        self.down2 = nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1)

        self.mid1 = ResBlock(base * 4, base * 4, t_dim)
        self.mid2 = ResBlock(base * 4, base * 4, t_dim)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, stride=2, padding=1)
        self.dec2 = ResBlock(base * 4, base * 2, t_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)
        self.dec1 = ResBlock(base * 2, base, t_dim)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, c_out, 1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def static_condition(self,cond):
        static=cond[:1] if cond.stride(0)==0 else cond
        bias=self.in_conv.bias
        w_c=self.in_conv.weight[:,C_STATE:].contiguous()
        return F.conv2d(sphere_pad(static,1),w_c,bias)

    def forward(self,x,t=None,static=None,w_x=None):
        te=self.time_emb(t) if self.time_emb is not None and t is not None else None
        if static is None:
            h0=self.in_conv(sphere_pad(x,1))
        else:
            wx=self.in_conv.weight[:,:C_STATE].contiguous() if w_x is None else w_x
            h0=F.conv2d(sphere_pad(x,1),wx)+static
        h1 = self.enc1(h0, te)                      # (B, C, 32, 64)
        h2 = self.enc2(self.down1(h1), te)          # (B, 2C, 16, 32)
        m = self.mid2(self.mid1(self.down2(h2), te), te)  # (B, 4C, 8, 16)
        d2 = self.dec2(torch.cat([self.up2(m), h2], dim=1), te)
        d1 = self.dec1(torch.cat([self.up1(d2), h1], dim=1), te)
        return self.out_conv(F.silu(self.out_norm(d1)))


def cosine_alpha_bar(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    return torch.cos((t + s) / (1.0 + s) * (math.pi / 2.0)).square().clamp(1e-5, 1.0)


def channel_indices(scene_idx: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([i for i in range(15) if (scene_idx != 1 or i < 12) and (scene_idx != 2 or i % 3 != 2)], device=device)


def build_grid_geometry(lat: torch.Tensor, lon: torch.Tensor):
    phi = lat.double().deg2rad()
    lam = lon.double().deg2rad()
    pp, ll = torch.meshgrid(phi, lam, indexing="ij")
    xyz = torch.stack([pp.cos() * ll.cos(), pp.cos() * ll.sin(), pp.sin()], dim=-1).view(N_GRID, 3)
    dh = R_EARTH * torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist")
    area = phi.cos().float()
    area /= area.mean()
    geo = torch.stack([phi.float().sin(), phi.float().cos()], dim=0)[:, :, None].expand(2, N_LAT, N_LON).contiguous()
    return dh, area, geo


def build_cond(xb_std: torch.Tensor, rel_spread: torch.Tensor, obs_grid: torch.Tensor,
               obs_mask: torch.Tensor, geo: torch.Tensor) -> torch.Tensor:
    """Condition tensor: 15 state + 15 log-rel spread + 15 innovation-on-grid + 15 mask + 2 lat = 62 ch."""
    b = xb_std.shape[0]
    geo_b = geo[None].expand(b, -1, -1, -1)
    return torch.cat([xb_std, rel_spread, obs_grid, obs_mask, geo_b], dim=1)


def make_obs_tensors(ref_err: torch.Tensor, ch: torch.Tensor, sites: torch.Tensor,
                     g: torch.Generator, noise_std: float = 0.30) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse innovation field (target_err + noise) placed at observed (channel, site) entries."""
    mask = torch.zeros(C_STATE, N_GRID, device=ref_err.device, dtype=ref_err.dtype)
    idx = (ch[:, None] * N_GRID + sites).flatten()
    mask.view(-1)[idx] = 1.0
    noise = noise_std * torch.randn(ref_err.shape, generator=g, device=ref_err.device, dtype=ref_err.dtype)
    obs_grid = (ref_err + noise) * mask.view(C_STATE, N_LAT, N_LON)
    return obs_grid, mask.view(C_STATE, N_LAT, N_LON)


def zonal_highk_ratio(pred_err: torch.Tensor, target_err: torch.Tensor, k_min: int = 16) -> float:
    """High-wavenumber (k >= 16) zonal power ratio of predicted analysis over ERA5 target."""
    fp = torch.fft.rfft(pred_err, dim=-1)
    ft = torch.fft.rfft(target_err, dim=-1)
    ep = fp[..., k_min:].abs().square().mean().item()
    et = ft[..., k_min:].abs().square().mean().item()
    return float(ep / max(et, 1e-12))


def sample_train_batch(d, pool, area, geo, device, rng, g, batch_size: int, k_choices=(5, 8, 10, 15)):
    conds, targets = [], []
    n_train = len(d["ens_train"])
    scale = d["err_std"].to(device).view(C_STATE, 1, 1)
    mean = d["mean"].to(device).view(C_STATE, 1, 1)
    std = d["std"].to(device).view(C_STATE, 1, 1)
    for _ in range(batch_size):
        i = int(rng.integers(0, n_train))
        ens = d["ens_train"][i].to(device).float().view(24, C_STATE, N_LAT, N_LON)
        truth = d["era5_train"][i].to(device).float().view(C_STATE, N_LAT, N_LON)
        k = int(rng.choice(k_choices, p=[0.20, 0.45, 0.20, 0.15]))
        ek = ens[torch.randperm(24, device=device, generator=g)[:k]]
        xb = ens.mean(0) if rng.random() < 0.5 else ek.mean(0)
        xb_std = (xb - mean) / std
        s = ek.std(0, unbiased=False)
        rel_sp = (s / ((s * area[:, None]).mean((-2, -1), keepdim=True) + 1e-8)).clamp(0.01, 100.0).log()
        target_res = (truth - xb) / scale
        m = int(rng.integers(100, 221))
        mixed = rng.random() < 0.5
        m_igra = round(0.7 * m) if mixed else m
        sel = pool[torch.randperm(len(pool), device=device, generator=g)[:m_igra]]
        if mixed:
            w = area.repeat_interleave(N_LON).clone()
            w[sel] = 0.0
            extra = torch.multinomial(w, m - m_igra, replacement=False, generator=g)
            sel = torch.cat([sel, extra])
        scene = int(rng.choice(3, p=[0.5, 0.25, 0.25]))
        ch = channel_indices(scene, device)
        obs_g, obs_m = make_obs_tensors(target_res, ch, sel, g, noise_std=0.30)
        conds.append(build_cond(xb_std[None], rel_sp[None], obs_g[None], obs_m[None], geo)[0])
        targets.append(target_res)
    return torch.stack(conds, 0), torch.stack(targets, 0)


@torch.no_grad()
def infer_neural_inc(model, cond):
    return model(cond)


@torch.no_grad()
def infer_diffda_ddim(model, cond, n_steps: int = 50, gen: torch.Generator | None = None):
    b, _, h, w = cond.shape
    static = model.static_condition(cond)
    w_x = model.in_conv.weight[:, :C_STATE].contiguous()
    # Same prefix of draws for 1, 8 and 16 samples, even with CUDA's shape-dependent RNG.
    x = torch.stack([torch.randn((C_STATE, h, w), device=cond.device, generator=gen) for _ in range(b)])
    ts = torch.linspace(1.0, 0.0, n_steps + 1, device=cond.device)
    ab_seq = cosine_alpha_bar(ts)
    ab_seq[-1] = 1.0
    sqrt_ab = ab_seq.sqrt()
    sqrt_1mab = (1.0 - ab_seq).clamp_min(0.0).sqrt()
    for idx in range(n_steps):
        t_cur = ts[idx].expand(b)
        eps = model(x, t_cur, static, w_x)
        x0_hat = ((x - sqrt_1mab[idx] * eps) / sqrt_ab[idx]).clamp(-8.0, 8.0)
        x = sqrt_ab[idx + 1] * x0_hat + sqrt_1mab[idx + 1] * eps
    return x


@torch.no_grad()
def infer_flowda_cfm(model, cond, n_steps: int = 10, gen: torch.Generator | None = None):
    """Midpoint ODE integration for straight-line OT-CFM from x_0 ~ N(0,I) to target residual."""
    b, _, h, w = cond.shape
    static = model.static_condition(cond)
    w_x = model.in_conv.weight[:, :C_STATE].contiguous()
    # Same prefix of draws for 1, 8 and 16 samples, even with CUDA's shape-dependent RNG.
    x = torch.stack([torch.randn((C_STATE, h, w), device=cond.device, generator=gen) for _ in range(b)])
    dt = 1.0 / n_steps
    for s in range(n_steps):
        t = torch.full((b,), s * dt, device=cond.device)
        v1 = model(x, t, static, w_x)
        x_mid = x + 0.5 * dt * v1
        t_mid = torch.full((b,), (s + 0.5) * dt, device=cond.device)
        v2 = model(x_mid, t_mid, static, w_x)
        x = x + dt * v2
    return x


def station_order(d, device):
    pool = d["igra_mask"].flatten().nonzero().flatten()
    assert len(pool) >= 320
    return pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(SEED))].to(device)


def case_inputs(d, split, i, proto, scene, sites, area, geo, device):
    # Preserve Phase 2A-v2's physical-space noise and order of arithmetic.
    scale, mean, std = (d[k].to(device).view(C_STATE, 1, 1) for k in ("err_std", "mean", "std"))
    ens = d["ens_" + split][i].to(device).float().view(-1, C_STATE, N_LAT, N_LON)
    ref = d["era5_" + split][i].to(device).float().view(C_STATE, N_LAT, N_LON)
    xb = (ens if proto == "A" else ens[:8]).mean(0)
    s = ens[:8].std(0, unbiased=False)
    rel = (s / ((s * area[:, None]).mean((-2, -1), keepdim=True) + 1e-8)).clamp(.01, 100.).log()
    g = torch.Generator(device=device).manual_seed((50000 if split == "val" else 80000) + i)
    noise = torch.randn(ref.shape, generator=g, device=device)
    obs = ((ref + .30 * scale * noise) - xb) / scale
    mask = torch.zeros_like(obs)
    idx = channel_indices(scene, device)[:, None] * N_GRID + sites
    mask.view(-1)[idx] = 1
    cond = build_cond(((xb - mean) / std)[None], rel[None], (obs * mask)[None], mask[None], geo)
    return cond, (ref - xb) / scale, xb, ref


def posterior_mean(model, kind, cond, seed, n_ens, steps):
    if kind == "inc":
        assert n_ens == 1
        return infer_neural_inc(model, cond)[0]
    gen = torch.Generator(device=cond.device).manual_seed(seed)
    sampler = infer_diffda_ddim if kind == "diffda" else infer_flowda_cfm
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=cond.is_cuda and torch.cuda.is_bf16_supported()):
        draws = sampler(model, cond.expand(n_ens, -1, -1, -1), n_steps=steps, gen=gen)
    return draws.mean(0)


@torch.no_grad()
def eval_val_nrmse(model, kind, d, area, geo, device, smoke=False):
    """Single fixed network. Take each protocol's root after pooling all dates."""
    model.eval()
    sites = station_order(d, device)[:160].sort().values
    assert len(d["era5_val"]) == len(d["ens_val"]) == 89
    n, steps = {"inc": (1, 1), "diffda": (4, 20), "flowda": (4, 10)}[kind]
    scores = []
    for i in range(2 if smoke else 89):
        for proto in ("A", "B"):
            cond, target, _, _ = case_inputs(d, "val", i, proto, 0, sites, area, geo, device)
            pred = posterior_mean(model, kind, cond, 65000 + i, n, steps)
            scores.append(((pred - target).square() * area[:, None]).mean())
    a, b = torch.stack(scores).view(-1, 2).mean(0).sqrt().tolist()
    if not math.isfinite(a + b):
        raise ValueError("Non-finite validation score")
    return a, b


def cpu_snapshot(model):
    return {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}


def train_model(kind: str, d, pool, area, geo, device, epochs: int, steps_per_epoch: int, batch_size: int, out_dir: Path, smoke: bool, *, resume=True, stop_after=None, cache_id=None):
    torch.manual_seed(SEED)
    if kind == "inc":
        model = SphericalUNet(c_in=62, c_out=C_STATE, base=64, use_time=False).to(device)
    else:
        model = SphericalUNet(c_in=62 + C_STATE, c_out=C_STATE, base=64, use_time=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    ema=deepcopy(model).eval().requires_grad_(False)
    stale=0
    warm=min(10,max(1,epochs//10)) if kind=="diffda" and epochs>1 else 0
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i: (i+1)/warm if i<warm else
                .5*(1+math.cos(math.pi*(i-warm)/(epochs-warm))))
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))
    ckpt_path = out_dir / f"3090_{kind}{'_smoke' if smoke else ''}_resume.pt"
    aw = area[None, None, :, None]
    rng = np.random.default_rng(SEED)
    g = torch.Generator(device=device).manual_seed(SEED)
    history = []
    val_history = []
    best_val, best_epoch, best_state = math.inf, 0, None
    start = 0
    freq = {"inc": 2, "diffda": 10, "flowda": 5}[kind]
    cfg = dict(kind=kind, epochs=epochs, steps=steps_per_epoch, batch_size=batch_size,
               seed=SEED, smoke=smoke, version=3, tf32=False, amp=str(amp_dtype), cache=cache_id)
    if resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if "optimizer" not in state:
            print(f"Ignoring legacy weight-only file {ckpt_path}", flush=True)
        else:
            if state["config"] != cfg:
                raise ValueError("Checkpoint configuration changed. Use --no-resume for a new run.")
            model.load_state_dict(state["model"])
            ema.load_state_dict(state["ema"])
            stale=state["stale"]
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            scaler_amp.load_state_dict(state["scaler"])
            start = state["epoch"]
            best_val, best_epoch, best_state = state["best_val"], state["best_epoch"], state["best_model"]
            history, val_history = state["history"], state["val_history"]
            rng.bit_generator.state = state["np_rng_state"]
            g.set_state(state["generator_rng_state"])
            torch.set_rng_state(state["torch_cpu_rng_state"])
            if device.type=="cuda": torch.cuda.set_rng_state(state["torch_cuda_rng_state"], device)
            assert start == len(history) == len(val_history) == sched.last_epoch
            print(f"[{kind}] restored epoch {start}/{epochs}", flush=True)
        del state

    print(f"[{kind}] Training {n_params/1e6:.2f}M params | epochs={epochs} steps/ep={steps_per_epoch} bs={batch_size}", flush=True)
    for ep in range(start, epochs):
        if kind=='diffda' and stale>=6:
            break
        t0 = time.perf_counter()
        model.train()
        ep_losses = []
        for _ in range(steps_per_epoch):
            cond, target = sample_train_batch(d, pool, area, geo, device, rng, g, batch_size)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                if kind == "inc":
                    pred = model(cond)
                    loss = ((pred - target).square() * aw).mean()
                elif kind == "diffda":
                    t = torch.rand(cond.shape[0], device=device, generator=g).clamp(1e-4, 1.0 - 1e-4)
                    ab = cosine_alpha_bar(t)[:, None, None, None]
                    eps = torch.randn(target.shape, device=device, generator=g)
                    xt = ab.sqrt() * target + (1.0 - ab).sqrt() * eps
                    eps_hat = model(torch.cat([xt, cond], dim=1), t)
                    loss = ((eps_hat - eps).square() * aw).mean()
                elif kind == "flowda":
                    t = torch.rand(cond.shape[0], device=device, generator=g)
                    x0 = torch.randn(target.shape, device=device, generator=g)
                    tv = t[:, None, None, None]
                    xt = (1.0 - tv) * x0 + tv * target
                    v_target = target - x0
                    v_hat = model(torch.cat([xt, cond], dim=1), t)
                    loss = ((v_hat - v_target).square() * aw).mean()
                else:
                    raise ValueError(kind)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler_amp.step(opt)
            scaler_amp.update()
            ep_losses.append(loss.detach())
            if kind=="diffda":
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()),[p.detach() for p in model.parameters()],.01)
        sched.step()
        row = {"epoch": ep + 1, "loss": float(torch.stack(ep_losses).mean()), "sec": time.perf_counter() - t0}
        history.append(row)
        val_row = dict(epoch=ep+1, train_loss=row["loss"], val_nrmse=None)
        check_val = smoke or (ep+1) % freq == 0 or ep+1 == epochs
        if check_val:
            candidate=ema if kind=="diffda" else model
            va, vb = eval_val_nrmse(candidate, kind, d, area, geo, device, smoke)
            score = (va + vb) / 2
            val_row.update(val_nrmse=score, A=va, B=vb)
            if score < best_val:
                best_val, best_epoch, best_state = score, ep+1, cpu_snapshot(candidate)
                stale=0
            else:
                stale+=1
        val_history.append(val_row)
        if check_val or (ep+1) % 10 == 0 or stop_after==ep+1:
            atomic_save(dict(config=cfg, epoch=ep+1, model=model.state_dict(), best_model=best_state,
                             best_val=best_val, best_epoch=best_epoch, optimizer=opt.state_dict(),
                             scheduler=sched.state_dict(), scaler=scaler_amp.state_dict(),
                             history=history, val_history=val_history,
                             np_rng_state=rng.bit_generator.state, generator_rng_state=g.get_state(),
                             torch_cpu_rng_state=torch.get_rng_state(),
                             ema=ema.state_dict(),stale=stale,torch_cuda_rng_state=torch.cuda.get_rng_state(device) if device.type=="cuda" else None), ckpt_path)
            print(f"[{kind}] {ep+1}/{epochs} val={val_row['val_nrmse']} best={best_val:.7f} @ {best_epoch}", flush=True)
        if stop_after == ep+1:
            return None
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(params=n_params, best_epoch=best_epoch, best_val_nrmse=best_val,
                       val_history=val_history, history=history, config=cfg)


@torch.no_grad()
def evaluate_model(kind: str, model, d, dh, pool, area, geo, device, *, n_days=None, ode_steps: int = 10, n_ens: int = 1):
    scale = d["err_std"].to(device).view(C_STATE, 1, 1)
    mean = d["mean"].to(device).view(C_STATE, 1, 1)
    std = d["std"].to(device).view(C_STATE, 1, 1)
    n_test = len(d["era5_test"]) if n_days is None else min(n_days, len(d["era5_test"]))
    out = dict(n_ens=n_ens, steps=ode_steps, n_days=n_test, A={})
    out.update(B={}, ood_density={})

    def _prep_case(i, proto, s_idx, sites):
        return (*case_inputs(d, "test", i, proto, s_idx, sites, area, geo, device), 95000 + i)

    def _infer(cond, seed):
        return posterior_mean(model, kind, cond, seed, n_ens, ode_steps)

    perm_pool = station_order(d, device)
    sites_160 = perm_pool[:160].sort().values
    active = (dh[:, sites_160] <= 1500.0).any(1).view(N_LAT, N_LON)
    void = ~active
    aw = area[:, None].double()
    aw_active = (aw * active.double()) / (aw * active.double()).mean()
    aw_void = (aw * void.double()) / (aw * void.double()).mean()

    # Standard 160-station evaluation across Protocols A & B, 3 scenarios
    for proto in ("A", "B"):
        for s_idx, s_name in enumerate(SCENES):
            g_mse, a_mse, v_mse, noda_v_mse, hk_ana_ratios, hk_inc_ratios, times_ms = [], [], [], [], [], [], []
            # Warmup for latency
            for _ in range(1 if n_test < 182 else 5):
                cond0, _, _, _, gen0 = _prep_case(0, proto, s_idx, sites_160)
                _infer(cond0, gen0)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            for i in range(n_test):
                cond, target_res, xb, ref, gen = _prep_case(i, proto, s_idx, sites_160)
                if device.type == "cuda":
                    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    pred_res = _infer(cond, gen)
                    ev1.record()
                    ev1.synchronize()
                    times_ms.append(ev0.elapsed_time(ev1))
                else:
                    t0 = time.perf_counter()
                    pred_res = _infer(cond, gen)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                err_sq = (pred_res - target_res).double().square()
                noda_sq = target_res.double().square()
                g_mse.append((err_sq * aw).mean().item())
                a_mse.append((err_sq * aw_active).mean().item())
                v_mse.append((err_sq * aw_void).mean().item())
                noda_v_mse.append((noda_sq * aw_void).mean().item())
                pred_ana = xb + pred_res * scale
                hk_ana_ratios.append(zonal_highk_ratio((pred_ana - mean) / std, (ref - mean) / std, k_min=16))
                hk_inc_ratios.append(zonal_highk_ratio(pred_res, target_res, k_min=16))
            void_nrmse = math.sqrt(np.mean(v_mse))
            noda_void_nrmse = math.sqrt(np.mean(noda_v_mse))
            rec = dict(
                combined_norm_rmse=math.sqrt(np.mean(g_mse)),
                da_active_norm_rmse=math.sqrt(np.mean(a_mse)),
                ocean_void_nrmse=void_nrmse,
                ocean_void_drift_vs_noda=void_nrmse - noda_void_nrmse,
                highk_analysis_ratio_k16=float(np.mean(hk_ana_ratios)),
                highk_inc_ratio_k16=float(np.mean(hk_inc_ratios)),
                per_sample_ms=float(np.mean(times_ms)),
            )
            out[proto][s_name] = rec
            print(f"[{kind} n={n_ens}@{ode_steps if kind=='flowda' else ('50' if kind=='diffda' else '1')}] {proto} {s_name}: "
                  f"g={rec['combined_norm_rmse']:.4f} a={rec['da_active_norm_rmse']:.4f} "
                  f"void_drift={rec['ocean_void_drift_vs_noda']:+.4f} hk_ana={rec['highk_analysis_ratio_k16']:.3f} ms={rec['per_sample_ms']:.1f}", flush=True)


    # Zero-shot cross-density OOD (80, 160, 320 stations; Protocol A IGRA Real)
    for m_sites in (80, 160, 320):
        if m_sites == 160:
            out["ood_density"]["160"] = out["A"][SCENES[0]]["combined_norm_rmse"]
            continue
        s_sub = perm_pool[:m_sites].sort().values
        g_mse = []
        for i in range(n_test):
            cond, target_res, _, _, gen = _prep_case(i, "A", 0, s_sub)
            pred_res = _infer(cond, gen)
            g_mse.append(((pred_res - target_res).double().square() * aw).mean().item())
        out["ood_density"][str(m_sites)] = math.sqrt(np.mean(g_mse))
    return out

def run(args):
    from flowgc.data import preload
    from flowgc.io_utils import atomic_save_json as save_json
    global SEED
    SEED=args.seed
    device=args.device
    out_dir=args.out
    data_path=args.data/'phase2_real_atm'/'outputs'/'wb2_ifs_ens_64x32_72h.pt'
    d = torch.load(data_path, map_location="cpu", mmap=True, weights_only=True)
    preload(d,device)
    dh, area, geo = build_grid_geometry(d["lat"].to(device), d["lon"].to(device))
    pool = d["igra_mask"].flatten().nonzero().flatten().to(device)

    out_json = out_dir / ("3090_heavy_baselines_smoke.json" if args.smoke else "3090_heavy_baselines_metrics.json")
    with data_path.open("rb") as stream:
        cache_id = hashlib.file_digest(stream, "sha256").hexdigest()
    assert len(d["ens_val"]) == 89 and len(d["ens_test"]) == 182
    meta = dict(device=torch.cuda.get_device_name(), data=str(data_path), smoke=args.smoke,
                version=3, tf32=False, seed=SEED, cache_sha256=cache_id,
                val_days=2 if args.smoke else 89, test_days=4 if args.smoke else 182,
                stations=station_order(d, device)[:160].sort().values.tolist(),
                timing="CUDA events, posterior sampling including ensemble reduction, ms per analysis",
                selection="mean of protocol A and B global validation NRMSE, 160 stations",
                validation_sampling={"inc":[2,1,1], "diffda":[10,20,4], "flowda":[5,10,4]},
                validation_sampling_order=["interval","steps","n_ens"])
    all_res = {"meta": meta}
    if out_json.exists() and not args.smoke:
        old = json.loads(out_json.read_text(encoding="utf-8"))

    if out_json.exists() and not args.no_resume:
        old=json.loads(out_json.read_bytes())
        if old['meta']!=meta:
            raise ValueError("Incompatible baseline configuration")
        all_res=old
    ep_map = {"inc": args.epochs_inc, "diffda": args.epochs_diffda, "flowda": args.epochs_flowda}
    specs = {"inc":[("NeuralIncDA_UNet",1)], "diffda":[("DiffDA_DDIM_50step",50)],
             "flowda":[("FlowDA_CFM_10step",10),("FlowDA_CFM_20step",20)]}
    for kind in args.only:
        if kind not in specs:
            continue
        params = (kind, d, pool, area, geo, device, 2 if args.smoke else ep_map[kind],
                  2 if args.smoke else args.steps_per_epoch, 2 if args.smoke else args.batch_size,
                  out_dir, args.smoke)
        if args.smoke:
            # Force a real interruption and reconstruction before the second epoch.
            train_model(*params, resume=False, stop_after=1, cache_id=cache_id)
        model, detail = train_model(*params, resume=args.smoke or not args.no_resume, cache_id=cache_id)
        assert detail["best_val_nrmse"] == min(v["val_nrmse"] for v in detail["val_history"]
                                               if v["val_nrmse"] is not None)
        for label, steps in specs[kind]:
            rec = dict(**detail, sampling={})
            for n in {"inc":(1,), "diffda":(1,8,16), "flowda":(1,8,16)}[kind]:
                scores = evaluate_model(kind, model, d, dh, pool, area, geo, device,
                                        n_days=meta["test_days"], ode_steps=steps, n_ens=n)
                rec["sampling"][str(n)] = scores
                if n == 1:
                    # Preserve original JSON access for existing analysis scripts.
                    rec.update({k:scores[k] for k in ("A","B","ood_density")})
            all_res[label] = rec
            save_json(all_res, out_json)
        del model
        torch.cuda.empty_cache()
    print(f"DONE. Saved -> {out_json}", flush=True)
