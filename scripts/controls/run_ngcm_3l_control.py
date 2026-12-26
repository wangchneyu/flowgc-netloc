"""Experiment B2: Controlled within-NeuralGCM 3-level (500/700/850 hPa) depth comparison.

Strictly read-only access to phase3_multilevel_13L/outputs/cache_13L/.
ZERO data download. Writes ONLY under <out>/.
Changes ONLY vertical depth (13L -> 3L) while keeping forecast model (NeuralGCM-ENS),
chronological splits (418/56/89), 48 IGRA sites, LH/LV scales, Sphere3DBlock architecture,
40 epochs, optimizer, loss weights, and SEED=2026 identical to Phase 3B.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from torch import nn
import torch.nn.functional as F

sys.dont_write_bytecode = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

parser_init = argparse.ArgumentParser(add_help=False)
parser_init.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing phase3_multilevel_13L/outputs/.")
parser_init.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/revision_controls/outputs).")
_INIT_ARGS, _ = parser_init.parse_known_args()
ROOT = _INIT_ARGS.root.resolve()
CACHE = ROOT / "phase3_multilevel_13L" / "outputs" / "cache_13L"
OUT = (_INIT_ARGS.out if _INIT_ARGS.out is not None else ROOT / "revision_controls" / "outputs").resolve()
D = torch.device("cuda")
N = 32 * 64
SEED = 2026
SHA = "5f1545af3777836609732f2eadda6ae9f92a20e5d1514c06c97f6465ca12cdcd"
LH = (450.0, 900.0, 1800.0, 3600.0)
LV = (0.25, 0.55, 1.10, 2.20)
KS = (8, 15, 25, 50)
LEVELS_13 = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
LVL_IDX = [7, 9, 10]
LEVELS = [500, 700, 850]
SCENES = ("Full_3L_IGRA", "UpperToBL_3L")
FULL = "Full_FlowGC_NGCM3L"
SHARED = "w/o_3D_NonSeparable_NGCM3L"
GC = "GC_NGCM3L_CrossTuned"
BASE = "NeuralGCM3L_NoDA"
GRID = list(itertools.product((600, 900, 1200, 1600, 2200, 3000),
                              (0.30, 0.55, 0.90, 1.40, 2.20),
                              (0.25, 0.50, 0.75, 1.00)))


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def gas(d: torch.Tensor, length: float) -> torch.Tensor:
    x = d.double() / length
    a, b = x.clamp_max(1), x.clamp(1, 2)
    near = 1 - 5 * a**2 / 3 + 5 * a**3 / 8 + a**4 / 2 - a**5 / 4
    far = 4 - 5 * b + 5 * b**2 / 3 + 5 * b**3 / 8 - b**4 / 2 + b**5 / 12 - 2 / (3 * b)
    return torch.where(x <= 1, near, torch.where(x < 2, far, 0.0)).float()


class _SolveSPD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S, rhs, L):
        w = torch.cholesky_solve(rhs, L)
        ctx.save_for_backward(L, w)
        return w

    @staticmethod
    def backward(ctx, grad):
        L, w = ctx.saved_tensors
        db = torch.cholesky_solve(grad, L)
        ds = -db @ w.T
        return 0.5 * (ds + ds.T), db, None


def solve(lam, ay, rhs):
    S = (ay.T @ ay) / (len(ay) - 1)
    if lam is not None:
        S = S * lam
    S.diagonal().add_(0.09)
    L, info = torch.linalg.cholesky_ex(S.detach())
    return (_SolveSPD.apply(S, rhs, L) if S.requires_grad else torch.cholesky_solve(rhs, L)), info


class Geometry3L:
    def __init__(self, lat, lon, levels, lv):
        self.lat, self.lon = lat.double().deg2rad(), lon.double().deg2rad()
        p, l = torch.meshgrid(self.lat, self.lon, indexing="ij")
        xyz = torch.stack((p.cos() * l.cos(), p.cos() * l.sin(), p.sin()), -1).view(N, 3)
        self.dh = 6371.0 * torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist")
        self.area = self.lat.cos().float()
        self.area /= self.area.mean()
        self.p = levels.double().log()
        self.dv = (self.p[:, None] - self.p).abs()
        self.L = len(levels)
        assert self.L == 3
        self.ch = torch.arange(5 * self.L, device=lat.device)
        self.all = torch.arange(5 * self.L * N, device=lat.device)
        self.hh = torch.stack([gas(self.dh, h) for h in LH])
        self.vv = torch.stack([gas(self.dv, v) for v in lv])
        self.lv = lv


class Network3L:
    def __init__(self, g: Geometry3L, scene: int, sites: torch.Tensor, scale: torch.Tensor):
        ch = g.ch
        if scene == 1:  # UpperToBL_3L: keep 500 & 700 hPa (level idx 0, 1), withhold 850 hPa (idx 2)
            ch = ch[ch % 3 < 2]
        self.g, self.scene, self.ch, self.sites = g, scene, ch, sites
        self.M = len(ch) * len(sites)
        assert self.M == (720 if scene == 0 else 480)
        self.loc = sites.repeat(len(ch))
        self.types = ch.repeat_interleave(len(sites))
        depths = g.p[ch % 3]
        self.depth = depths.repeat_interleave(len(sites))
        self.dist = g.dh[self.loc[:, None], self.loc]
        self.hoo = g.hh[:, self.loc[:, None], self.loc]
        ci = torch.arange(len(ch), device=sites.device).repeat_interleave(len(sites))
        self.voo = torch.stack([gas((depths[:, None] - depths).abs(), v) for v in g.lv])[:, ci[:, None], ci]
        self.hh_f = g.hh[:, :, sites]
        self.vv_f = torch.stack([gas((g.p[:, None] - depths).abs(), r) for r in g.lv])
        self.all_ids = (ch[:, None] * N + sites).flatten()
        self.scale = scale.flatten()[self.types]
        self._vc = self.vv_f.repeat_interleave(len(sites), dim=2)
        self.radius = None

    def observe(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(-4)[..., self.all_ids] / self.scale

    def gc(self, param):
        h, v, gamma = param
        g = self.g
        label = self.types // g.L
        if self.radius != h:
            self.radius = h
            self.gc_h = gas(self.dist, h)
        depths = g.p[self.ch % 3]
        levels = gas((depths[:, None] - depths).abs(), v)
        ci = torch.arange(len(self.ch), device=self.sites.device).repeat_interleave(len(self.sites))
        oo = self.gc_h * levels[ci[:, None], ci] * torch.where(label[:, None] == label, 1.0, gamma)
        cv = torch.where(g.ch[:, None] // g.L == self.ch // g.L, 1.0, gamma)
        part = (gas(g.dh[:, self.sites], h), gas((g.p[g.ch % g.L, None] - depths).abs(), v) * cv)
        return oo, part

    def obs_lam(self, o: torch.Tensor) -> torch.Tensor:
        q = o.view(self.M, 4, 8).transpose(0, 1)
        return (torch.bmm(q, q.transpose(1, 2)) * self.hoo * self.voo).sum(0)

    def cross(self, u: torch.Tensor, o: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        g = self.g
        base = g.ch[rows // N] % g.L
        prod = torch.bmm(u[rows].view(-1, 4, 8).transpose(0, 1), o.view(-1, 4, 8).permute(1, 2, 0))
        return (prod * g.hh[:, rows[:, None] % N, self.loc] * self._vc[:, base]).sum(0)

    def flow_delta(self, u, o, a, ay, w):
        k, L = len(a), self.g.L
        U = u.reshape(5, L * N, 32).transpose(0, 1)
        q = o.view(-1, 4, 8).transpose(0, 1)[:, :, :, None] * (ay.T * w)[None, :, None, :]
        q = torch.bmm(self.vv_f, q.reshape(4, len(self.ch), -1)).view(4, L, len(self.sites), -1)
        q = torch.bmm(self.hh_f, q.transpose(1, 2).reshape(4, len(self.sites), -1)).view(4, N, L, 8, k)
        out = torch.bmm(U, q.permute(2, 1, 0, 3, 4).reshape(L * N, 32, k))
        return (out.transpose(0, 1).reshape(-1, k) * a.T).sum(1) / (k - 1)

    def gc_delta(self, part, a, ay, w):
        h, v = part
        k, r = len(a), w.shape[1]
        q = (ay.T[:, :, None] * w[:, None, :]).reshape(len(self.ch), -1)
        q = (v @ q).view(5 * self.g.L, len(self.sites), -1).transpose(0, 1).reshape(len(self.sites), -1)
        z = (h @ q).view(N, 5 * self.g.L, k, r).transpose(0, 1).reshape(-1, k, r)
        return (z * a.T[:, :, None]).sum(1) / (k - 1)


def pair3L(g: Geometry3L, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    h = g.hh[:, i[:, None] % N, i % N]
    v = g.vv[:, i[:, None] // N % g.L, i // N % g.L]
    z = u[i].reshape(-1, 4, 8).transpose(0, 1)
    return (torch.bmm(z, z.transpose(1, 2)) * h * v).sum(0)


def dynamics3L(x: torch.Tensor, g: Geometry3L) -> torch.Tensor:
    z, t, u, v, _ = x.unbind(1)
    cos = g.lat.float().cos()[:, None]
    dx = 6371000.0 * cos * (g.lon[1] - g.lon[0]).float()

    def east(f):
        return (f.roll(-1, -1) - f.roll(1, -1)) / (2 * dx)

    def north(f):
        return torch.gradient(f, spacing=(g.lat.float(),), dim=(-2,), edge_order=2)[0] / 6371000.0

    def vertical(f):
        return torch.gradient(f, spacing=(g.p.float(),), dim=(1,), edge_order=1)[0]

    return torch.stack(
        [east(v) - north(u * cos) / cos, torch.hypot(u, v),
         torch.hypot(east(t), north(t)), torch.hypot(east(z), north(z)),
         vertical(u), vertical(v), vertical(t)], 1
    )


def features3L(xb, e, g: Geometry3L, stats):
    x = (xb - stats["mean"]) / stats["std"]
    spread = e.std(0, unbiased=False)
    rel = spread / (spread * g.area[:, None]).mean((-2, -1), keepdim=True).clamp_min(1e-30)
    dyn = (dynamics3L(xb[None], g)[0] - stats["dyn_mean"]) / stats["dyn_std"]
    phi = g.lat.float()
    geom = torch.stack([
        a.expand(3, 32, 64) for a in [
            (g.p.float() - math.log(500))[:, None, None],
            phi.sin()[:, None],
            phi.cos()[:, None],
            x.new_tensor(1 / math.sqrt(len(e))),
        ]
    ])
    return torch.cat((x, rel.clamp(0.01, 100).log(), dyn, geom), 0)[None]


class Sphere3DBlock(nn.Module):
    """Exact same Sphere3DBlock as Phase 3B flowgc_3d_13L_models.py."""
    def __init__(self):
        super().__init__()
        self.horizontal = nn.Conv3d(64, 64, (1, 3, 3))
        self.vertical = nn.Conv3d(64, 64, (3, 1, 1))
        self.norm = nn.GroupNorm(8, 64)

    def forward(self, x):
        y = F.pad(x, (1, 1, 0, 0, 0, 0), mode="circular")
        y = self.horizontal(F.pad(y, (0, 0, 1, 1, 0, 0), mode="replicate"))
        y = self.vertical(F.pad(y, (0, 0, 0, 0, 1, 1), mode="replicate"))
        return x + F.silu(self.norm(y))


class FlowGCNetLocNGCM3L(nn.Module):
    """Exact same architecture as FlowGCNetLoc3D13L, differing ONLY in n_levels=3."""
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.body = nn.Sequential(nn.Conv3d(21, 64, 1), *[Sphere3DBlock() for _ in range(3)])
        self.head = nn.Conv3d(64, 160, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.alpha_res = nn.Parameter(torch.tensor(0.2))
        w = torch.tensor([0.25, 0.80, 0.50, 0.15])
        z = torch.zeros(5, 4, 8)
        z[:, :, 0] = 0.5 * w
        for j in range(5):
            z[j, :, j + 1] = math.sqrt(0.75) * w
        self.anchor = nn.Parameter(z.reshape(1, 5, 1, 1, 1, 32))
        u = F.normalize(z.flatten(1), dim=1)
        assert ((u @ u.T) - (0.75 * torch.eye(5) + 0.25)).abs().max() < 1e-6

    def forward(self, x):
        res = self.head(self.body(x)).reshape(-1, 5, 32, 3, 32, 64).permute(0, 1, 3, 4, 5, 2)
        if self.kind == SHARED:
            res = res.mean(dim=2, keepdim=True).expand_as(res)
        res = F.normalize(self.anchor + self.alpha_res * res, dim=-1)
        return res.reshape(-1, 32)


class _SlicedMemmap:
    def __init__(self, key: str, is_ens: bool):
        self.arr = np.load(CACHE / f"{key}.npy", mmap_mode="r")
        self.is_ens = is_ens
        if is_ens:
            assert self.arr.shape[3] == 13 and self.arr.dtype == np.float32
        else:
            assert self.arr.shape[2] == 13 and self.arr.dtype == np.float32

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        sl = np.take(self.arr[i], LVL_IDX, axis=2 if self.is_ens else 1)
        return torch.from_numpy(sl.copy())


def circular_mbb_indices(n: int, block_len: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    if block_len <= 1:
        return rng.integers(0, n, size=(n_boot, n))
    nb = math.ceil(n / block_len)
    starts = rng.integers(0, n, size=(n_boot, nb))
    return ((starts[:, :, None] + np.arange(block_len)[None, None, :]) % n).reshape(n_boot, nb * block_len)[:, :n]


def compare_pair(left, right, field: str, seed_off: int = 0):
    a = np.asarray(left["daily"][field], dtype=np.float64)
    b = np.asarray(right["daily"][field], dtype=np.float64)
    diff = b - a
    n = len(a)
    rng1 = np.random.default_rng(SEED + seed_off)
    ci_b1 = np.percentile(diff[circular_mbb_indices(n, 1, 10000, rng1)].mean(1), [2.5, 97.5]).tolist()
    rng5 = np.random.default_rng(SEED + seed_off + 500)
    idx5 = circular_mbb_indices(n, 5, 10000, rng5)
    d5 = diff[idx5].mean(1)
    r5 = 100.0 * d5 / b[idx5].mean(1)
    dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0
    return {
        "field": field,
        "cand": float(left[field]),
        "ref": float(right[field]),
        "abs_diff_ref_minus_cand": float(diff.mean()),
        "relative_pct": float(100.0 * (1.0 - left[field] / right[field])),
        "relative_daily_pct": float(100.0 * diff.mean() / b.mean()),
        "cohen_dz": dz,
        "wins": int((diff > 0).sum()),
        "n_days": n,
        "wilcoxon_p": float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(diff != 0) else 1.0,
        "iid_ci95_diff": [float(x) for x in ci_b1],
        "blocked_b5_ci95_diff": [float(x) for x in np.percentile(d5, [2.5, 97.5])],
        "blocked_b5_ci95_rel_pct": [float(x) for x in np.percentile(r5, [2.5, 97.5])],
    }


def main():
    parser = argparse.ArgumentParser(parents=[parser_init])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("Interpreter=" + sys.executable, torch.cuda.get_device_name(), "smoke=", args.smoke, flush=True)

    meta = torch.load(CACHE / "meta.pt", map_location="cpu", weights_only=True)
    assert meta["station_hash"] == SHA
    assert meta["levels_hpa"].tolist() == LEVELS_13
    assert [LEVELS_13[i] for i in LVL_IDX] == LEVELS

    p13 = json.loads((ROOT / "phase3_multilevel_13L" / "outputs" / "phase3_13L_metrics.json").read_text(encoding="utf-8"))

    data = {
        "ens_train": _SlicedMemmap("ens_train", True),
        "era5_train": _SlicedMemmap("era5_train", False),
        "ens_val": _SlicedMemmap("ens_val", True),
        "era5_val": _SlicedMemmap("era5_val", False),
        "ens_test": _SlicedMemmap("ens_test", True),
        "era5_test": _SlicedMemmap("era5_test", False),
    }
    stats = {k: meta[k][:, LVL_IDX, :, :].to(D).float() for k in ("mean", "std", "err_std")}
    g = Geometry3L(meta["lat"].to(D), meta["lon"].to(D), meta["levels_hpa"][LVL_IDX].to(D), LV)

    # Exact float64 dynamic feature mean/std strictly from train split.
    n_tr = len(data["ens_train"])
    s1 = torch.zeros(7, 3, device=D, dtype=torch.float64)
    s2 = torch.zeros(7, 3, device=D, dtype=torch.float64)
    n_elem = 0
    with torch.no_grad():
        for start in range(0, n_tr, 16):
            stop = min(start + 16, n_tr)
            xb_b = torch.from_numpy(np.take(data["ens_train"].arr[start:stop], LVL_IDX, axis=3).copy()).to(D).float().mean(1)
            dyn = dynamics3L(xb_b, g).double()
            assert torch.isfinite(dyn).all()
            s1 += dyn.sum(dim=(0, 3, 4))
            s2 += dyn.square().sum(dim=(0, 3, 4))
            n_elem += dyn.shape[0] * dyn.shape[3] * dyn.shape[4]
    dmean = s1 / n_elem
    dstd = (s2 / n_elem - dmean.square()).clamp_min(1e-24).sqrt()
    stats["dyn_mean"] = dmean.float().view(7, 3, 1, 1)
    stats["dyn_std"] = dstd.float().view(7, 3, 1, 1)

    pool = meta["igra_mask"].flatten().nonzero().flatten()
    assert len(pool) == 526
    sites_cpu = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(SEED))[:48]].sort().values
    assert sites_cpu.tolist() == p13["sites"], "Site mismatch vs Phase 3B!"
    pool_d, sites = pool.to(D), sites_cpu.to(D)
    nets = [Network3L(g, i, sites, stats["err_std"]) for i in (0, 1)]
    area = g.area[:, None]
    active = (g.dh[:, sites] <= 1500.0).any(1).view(32, 64)
    regions = {"global": area / area.mean(), "active": (active * area) / (active * area).mean()}

    n_train = 4 if args.smoke else len(data["ens_train"])
    n_val = 4 if args.smoke else len(data["ens_val"])
    n_test = 4 if args.smoke else len(data["ens_test"])
    epochs = 2 if args.smoke else 40
    out_json = OUT / ("b2_ngcm_3L_smoke.json" if args.smoke else "b2_ngcm_3L_metrics.json")
    ckpt_dir = OUT / ("b2_smoke" if args.smoke else "b2_ckpts")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def get_case(split, i, net):
        e = data[f"ens_{split}"][i].to(D).float()
        t = data[f"era5_{split}"][i].to(D).float()
        gen = torch.Generator(device=D).manual_seed((50000 if split == "val" else 80000) + i)
        obs = net.observe(t) + 0.3 * torch.randn(net.M, generator=gen, device=D)
        return e, t, obs

    def anomalies(e, net):
        y = net.observe(e)
        return ((e - e.mean(0)) / stats["err_std"]).flatten(1), y - y.mean(0)

    def predict(kind, model, xb, e, obs, net, gc_obj=None):
        a, ay = anomalies(e, net)
        rhs = (obs - net.observe(xb))[:, None]
        if kind == GC:
            lam, part = gc_obj
            w, info = solve(lam, ay, rhs)
            delta = net.gc_delta(part, a, ay, w)[:, 0]
        else:
            u = model(features3L(xb, e, g, stats))
            o = u[net.all_ids]
            w, info = solve(net.obs_lam(o), ay, rhs)
            delta = net.flow_delta(u, o, a, ay, w)
        return xb + delta.view_as(xb) * stats["err_std"], info

    def compute_loss(model, i, k, fixed, net, gen):
        ens = data["ens_train"][i].to(D).float()
        t = data["era5_train"][i].to(D).float()
        e = ens[torch.randperm(len(ens), generator=gen, device=D)[:k]]
        xb = ens.mean(0) if fixed else e.mean(0)
        a, ay = anomalies(e, net)
        u = model(features3L(xb, e, g, stats))
        o = u[net.all_ids]
        rhs = net.observe(t) - net.observe(xb) + 0.3 * torch.randn(net.M, device=D, generator=gen)
        noise = 0.3 * torch.randn(k, net.M, device=D, generator=gen)
        b = torch.cat((rhs[:, None], (noise - noise.mean(0) - ay).T), 1)
        w, info = solve(net.obs_lam(o), ay, b)
        target = ((t - xb) / stats["err_std"]).flatten()
        delta = net.flow_delta(u, o, a, ay, w[:, :1])
        post = ((delta - target).view(-1, 32, 64).square() * area).mean()
        idx = torch.randperm(a.size(1), generator=gen, device=D)[:256]
        small = a[:, idx]
        full = ens.flatten(1)[:, idx]
        full = (full - full.mean(0)) / stats["err_std"].flatten()[idx // N]
        cov = (pair3L(g, u, idx) * (small.T @ small / (k - 1)) - full.T @ full / (len(ens) - 1)).square().mean()
        cross = net.cross(u, o, idx) * (small.T @ ay / (k - 1))
        xa = small + (cross @ w[:, 1:]).T
        spread = ((xa - xa.mean(0)).square() * g.area[idx % N // 64]).mean().sqrt()
        reg = 0.15 * F.relu(0.85 * post.sqrt() - spread).square() + 0.03 * (spread - post.sqrt()).square()
        grid = u.reshape(15, 32, 64, 32)
        tv = (grid - grid.roll(1, 2)).square().mean() + (grid[:, 1:] - grid[:, :-1]).square().mean()
        return post + 0.15 * cov + 0.05 * reg + 0.01 * tv, info

    # Exact contraction check vs independent dense reference on val day 0.
    models = {}
    with torch.no_grad():
        m_chk = FlowGCNetLocNGCM3L(FULL).to(D).eval()
        e0, _, y0 = get_case("val", 0, nets[0])
        xb0 = e0.mean(0)
        a0, ay0 = anomalies(e0[:8], nets[0])
        u0 = m_chk(features3L(xb0, e0[:8], g, stats))
        o0 = u0[nets[0].all_ids]
        lam0 = nets[0].obs_lam(o0)
        w0, info0 = solve(lam0, ay0, (y0 - nets[0].observe(xb0))[:, None])
        sel = g.all[::47]
        ref = ((nets[0].cross(u0, o0, sel) * (a0[:, sel].T @ ay0 / 7)) @ w0).flatten()
        fast = nets[0].flow_delta(u0, o0, a0, ay0, w0)[sel]
        cerr = float((fast - ref).abs().max().item())
        assert cerr < 1e-5 and info0.item() == 0, f"Contraction check fail: {cerr}, info={info0.item()}"
        print(f"[contraction check] PASS max_abs_err={cerr:.3e}", flush=True)
        del m_chk

    @torch.no_grad()
    def validate(kind, model):
        model.eval()
        scores = []
        for net in nets:
            errs = []
            for i in range(n_val):
                e, t, y = get_case("val", i, net)
                for xb in (e.mean(0), e[:8].mean(0)):
                    pred, _ = predict(kind, model, xb, e[:8], y, net)
                    errs.append((((pred - t) / stats["err_std"]).square() * area).mean())
            scores.append(torch.stack(errs).view(-1, 2).mean(0).sqrt())
        return torch.stack(scores).mean(0).tolist()

    def train_one(kind: str):
        torch.manual_seed(SEED)
        model = FlowGCNetLocNGCM3L(kind).to(D)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        ckpt_path = ckpt_dir / f"{kind.replace('/', '_')}.pt"
        best, best_ep, best_sd, hist = math.inf, None, None, []
        if ckpt_path.exists():
            r = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(r["model"])
            opt.load_state_dict(r["optimizer"])
            sched.load_state_dict(r["scheduler"])
            best, best_ep, best_sd, hist = r["best_val"], r["best_epoch"], r["best_model"], r["history"]
            print(f"[resume {kind}] ep={len(hist)}/{epochs} best={best:.6f}@ep{best_ep}", flush=True)
        for ep in range(len(hist), epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            ep_t0 = time.perf_counter()
            gen = torch.Generator(device=D).manual_seed(SEED + ep)
            rng = np.random.default_rng(SEED + ep)
            losses, infos = [], []
            for step, i in enumerate(rng.permutation(n_train)):
                sc = int(rng.choice([0, 1], p=[0.65, 0.35]))
                s_rand = pool_d[torch.randperm(len(pool_d), device=D, generator=gen)[:48]]
                net = Network3L(g, sc, s_rand, stats["err_std"])
                k = int(rng.choice([5, 8, 10, 15], p=[0.20, 0.45, 0.20, 0.15]))
                loss, info = compute_loss(model, int(i), k, rng.random() < 0.5, net, gen)
                infos.append(info)
                (loss / min(8, n_train - step // 8 * 8)).backward()
                losses.append(loss.detach())
                if (step + 1) % 8 == 0 or step + 1 == n_train:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step()
            fails = int((torch.stack(infos) > 0).sum())
            assert fails == 0, f"Cholesky failure in {kind} ep {ep+1}: {fails}"
            va = vb = score = None
            if (ep + 1) % 2 == 0 or ep + 1 == epochs:
                va, vb = validate(kind, model)
                score = 0.5 * (va + vb)
                if score < best:
                    best, best_ep = score, ep + 1
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            row = {"epoch": ep + 1, "loss_total": float(torch.stack(losses).mean()), "val_A": va, "val_B": vb,
                   "val_mean": score, "train_cholesky_failures": fails, "seconds": time.perf_counter() - ep_t0}
            hist.append(row)
            save(ckpt_path, {"model": model.state_dict(), "best_model": best_sd, "best_epoch": best_ep,
                             "best_val": best, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "history": hist})
            if (ep + 1) % 4 == 0 or ep + 1 == epochs or args.smoke:
                print(f"[{kind}] ep={ep+1:02d}/{epochs} loss={row['loss_total']:.5f} val={score} ({row['seconds']:.1f}s)", flush=True)
        model.load_state_dict(best_sd)
        model.eval()
        models[kind] = model
        return {"params": sum(p.numel() for p in model.parameters()), "best_epoch": best_ep, "best_val": best, "history": hist}

    train_info = {}
    for kind in (FULL, SHARED):
        train_info[kind] = train_one(kind)

    # Validation-only GC tuning (exact same grid as Phase 3B).
    gc_best = {}
    with torch.no_grad():
        grid = GRID[:2] if args.smoke else GRID
        net0 = nets[0]
        for k in KS:
            pool_v = []
            for i in range(n_val):
                e, t, y = get_case("val", i, net0)
                a, ay = anomalies(e[:k], net0)
                xb = torch.stack((e.mean(0), e[:k].mean(0)))
                rhs = (y - net0.observe(xb)).T.contiguous()
                err = ((xb - t) / stats["err_std"]).flatten(1).T
                pool_v.append((a, ay, rhs, err))
            best_row = None
            for param in grid:
                lam, part = net0.gc(param)
                scs = []
                for a, ay, rhs, err in pool_v:
                    w, info = solve(lam, ay, rhs)
                    assert info.item() == 0
                    inc = net0.gc_delta(part, a, ay, w)
                    scs.append(((inc + err).view(-1, 32, 64, 2).square() * area[..., None]).mean((0, 1, 2)))
                va, vb = torch.stack(scs).mean(0).sqrt().tolist()
                val_m = 0.5 * (va + vb)
                if best_row is None or val_m < best_row["validation"]:
                    best_row = {"params": list(param), "A": va, "B": vb, "validation": val_m}
            gc_best[str(k)] = best_row
            print(f"[GC tune] K={k} -> {best_row}", flush=True)
            del pool_v

    @torch.no_grad()
    def measure(kind, k, proto, net):
        gc_obj = net.gc(gc_best[str(k)]["params"]) if kind == GC else None
        times, infos, errs = [], [], []
        for i in range(n_test):
            e, t, y = get_case("test", i, net)
            xb = (e if proto == "A" else e[:k]).mean(0)
            if kind == BASE:
                pred = xb
            else:
                if i == 0:
                    for _ in range(5):
                        predict(kind, models.get(kind), xb, e[:k], y, net, gc_obj)
                    torch.cuda.synchronize()
                s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s_ev.record()
                pred, info = predict(kind, models.get(kind), xb, e[:k], y, net, gc_obj)
                e_ev.record()
                e_ev.synchronize()
                times.append(s_ev.elapsed_time(e_ev))
                infos.append(int(info.item()))
            err = ((pred - t).double() / stats["err_std"]).square()
            errs.append(torch.stack([(err * w).mean((-2, -1)) for w in regions.values()]))
        x = torch.stack(errs)
        assert torch.isfinite(x).all()
        vals = {key: x[:, j].mean((1, 2)) for j, key in enumerate(regions)}
        for j, p in enumerate(LEVELS):
            vals[str(p)] = x[:, 0, :, j].mean(1)
        row = {key: float(v.mean().sqrt().item()) for key, v in vals.items()}
        row["daily"] = {key: [float(z) for z in v.sqrt().tolist()] for key, v in vals.items()}
        row["da_ms"] = float(np.mean(times)) if times else None
        row["cholesky_fail_pct"] = 100.0 * sum(c > 0 for c in infos) / len(infos) if infos else None
        return row

    @torch.no_grad()
    def audit_psd(kind, proto, net):
        diags = []
        far = net.dist > 7200.0
        for i in range(n_test):
            e, _, _ = get_case("test", i, net)
            xb = (e if proto == "A" else e[:8]).mean(0)
            u = models[kind](features3L(xb, e[:8], g, stats))
            o = u[net.all_ids]
            lam = net.obs_lam(o).double()
            y = net.observe(e[:8])
            ay = (y - y.mean(0)).double()
            lo = float(torch.linalg.eigvalsh(0.5 * (lam + lam.T))[0].item())
            sc = lam * (ay.T @ ay / 7.0)
            sch = float(torch.linalg.eigvalsh(0.5 * (sc + sc.T))[0].item())
            diags.append({"lambda_min": lo, "schur_min": sch,
                          "diag_error": float((lam.diag() - 1).abs().max().item()),
                          "far_max": float(lam.masked_fill(~far, 0).abs().max().item())})
        return {
            "psd_violation_pct": 100.0 * sum(min(r["lambda_min"], r["schur_min"]) < -1e-6 for r in diags) / len(diags),
            "min_lambda": min(r["lambda_min"] for r in diags),
            "min_schur": min(r["schur_min"] for r in diags),
            "max_diag_error": max(r["diag_error"] for r in diags),
            "far_max": max(r["far_max"] for r in diags),
        }

    tables = {"A": {}, "B": {}}
    audits = {}
    for sname, net in zip(SCENES, nets):
        for proto in ("A", "B"):
            rows = tables[proto][sname] = {}
            for kind, ks in ((BASE, (8, 50)), (GC, KS), (FULL, (8, 15, 25)), (SHARED, (8,))):
                for k in ks:
                    rows[f"{kind}_K{k}"] = measure(kind, k, proto, net)
            audits[f"{proto}_{sname}"] = audit_psd(FULL, proto, net)
            assert audits[f"{proto}_{sname}"]["psd_violation_pct"] == 0.0
            assert audits[f"{proto}_{sname}"]["max_diag_error"] < 1e-6
            assert audits[f"{proto}_{sname}"]["far_max"] == 0.0
            print(f"[eval] Proto{proto} {sname}: GC8={rows[f'{GC}_K8']['global']:.5f} "
                  f"SH8={rows[f'{SHARED}_K8']['global']:.5f} FULL8={rows[f'{FULL}_K8']['global']:.5f} "
                  f"850={rows[f'{FULL}_K8']['850']:.5f} vs SH8_850={rows[f'{SHARED}_K8']['850']:.5f}", flush=True)

    comps = {}
    for proto in ("A", "B"):
        comps[proto] = {}
        for sname in SCENES:
            rows = tables[proto][sname]
            d = {}
            for fld in ("global", "active", "500", "700", "850"):
                d[f"Full_vs_Shared__{fld}"] = compare_pair(rows[f"{FULL}_K8"], rows[f"{SHARED}_K8"], fld, 10)
                d[f"Full_vs_GC__{fld}"] = compare_pair(rows[f"{FULL}_K8"], rows[f"{GC}_K8"], fld, 20)
            d["K25_vs_GC50__global"] = compare_pair(rows[f"{FULL}_K25"], rows[f"{GC}_K50"], "global", 30)
            comps[proto][sname] = d

    # Controlled within-NeuralGCM amplification ratio (13L vs 3L).
    r13_full_A = p13["comparisons"]["A"]["Full_13L_IGRA"]["Full_FlowGC_13L vs w/o_3D_NonSeparable_13L"]["global"]["relative_pct"]
    r13_bl_A = p13["comparisons"]["A"]["UpperToBL_Extrap"]["Full_FlowGC_13L vs w/o_3D_NonSeparable_13L"]["BL"]["relative_pct"]
    r13_jet_A = p13["comparisons"]["A"]["LowerToJet_Extrap"]["Full_FlowGC_13L vs w/o_3D_NonSeparable_13L"]["Jet"]["relative_pct"]
    r13_strat_A = p13["comparisons"]["A"]["Full_13L_IGRA"]["Full_FlowGC_13L vs w/o_3D_NonSeparable_13L"]["Stratosphere"]["relative_pct"]

    r3_full_A = comps["A"]["Full_3L_IGRA"]["Full_vs_Shared__global"]["relative_pct"]
    r3_850_A = comps["A"]["UpperToBL_3L"]["Full_vs_Shared__850"]["relative_pct"]
    r3_full_850_A = comps["A"]["Full_3L_IGRA"]["Full_vs_Shared__850"]["relative_pct"]
    r3_full_B = comps["B"]["Full_3L_IGRA"]["Full_vs_Shared__global"]["relative_pct"]
    r3_850_B = comps["B"]["UpperToBL_3L"]["Full_vs_Shared__850"]["relative_pct"]

    amp = {
        "within_ngcm_3L_Full_global_A_pct": r3_full_A,
        "within_ngcm_3L_Full_850_A_pct": r3_full_850_A,
        "within_ngcm_3L_UpperToBL_850_A_pct": r3_850_A,
        "within_ngcm_3L_Full_global_B_pct": r3_full_B,
        "within_ngcm_3L_UpperToBL_850_B_pct": r3_850_B,
        "ngcm_13L_Full_global_A_pct": r13_full_A,
        "ngcm_13L_UpperToBL_BL_A_pct": r13_bl_A,
        "ngcm_13L_LowerToJet_Jet_A_pct": r13_jet_A,
        "ngcm_13L_Full_Strat_A_pct": r13_strat_A,
        "ratio_13L_global_over_3L_global_A": float(r13_full_A / r3_full_A) if abs(r3_full_A) > 1e-9 else None,
        "ratio_13L_BL_over_3L_850_A": float(r13_bl_A / r3_850_A) if abs(r3_850_A) > 1e-9 else None,
        "ratio_13L_Jet_over_3L_850_A": float(r13_jet_A / r3_850_A) if abs(r3_850_A) > 1e-9 else None,
        "ratio_13L_Strat_over_3L_global_A": float(r13_strat_A / r3_full_A) if abs(r3_full_A) > 1e-9 else None,
    }

    out = {
        "experiment": "B2: Controlled within-NeuralGCM 3L (500/700/850 hPa) vs 13L (50-1000 hPa) depth comparison",
        "smoke": args.smoke,
        "runtime_seconds": time.time() - t0,
        "levels_hpa": LEVELS,
        "level_indices_in_13L": LVL_IDX,
        "sites": sites_cpu.tolist(),
        "counts": {"train": n_train, "val": n_val, "test": n_test},
        "obs_counts": [nets[0].M, nets[1].M],
        "contraction_max_abs_err": cerr,
        "training": train_info,
        "gc_best": gc_best,
        "audits": audits,
        "tables": tables,
        "comparisons": comps,
        "within_ngcm_amplification": amp,
    }
    save(out_json, out)

    print("\n=== B2 WITHIN-NEURALGCM 3L vs 13L SUMMARY ===", flush=True)
    for k, v in amp.items():
        print(f"  {k}: {v}", flush=True)
    print(f"  Runtime: {out['runtime_seconds']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
