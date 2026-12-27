"""Flow-dependent PSD localization kernels and differentiable EnKF update."""
from __future__ import annotations

from typing import Dict, Tuple
import torch
from torch import nn
import torch.nn.functional as F

SCALES = (4.0, 8.0, 14.0, 22.0)
GRID = 64
RANK_PER_SCALE = 8
STATE_SIZE = 2 * GRID * GRID
_LOCALIZATION_TABLE_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _coords(indices: torch.Tensor) -> torch.Tensor:
    p = indices % (GRID * GRID)
    return torch.stack((torch.div(p, GRID, rounding_mode="floor"), p % GRID), dim=-1).float()


def periodic_distances(a: torch.Tensor, b: torch.Tensor, n: int = GRID) -> torch.Tensor:
    dy = (a[:, None, 0] - b[None, :, 0]).abs()
    dx = (a[:, None, 1] - b[None, :, 1]).abs()
    return torch.sqrt(torch.minimum(dy, n - dy).square() + torch.minimum(dx, n - dx).square())


from flowgc.kernels import gaspari_cohn, torus_chordal_1d

def localization_tables(device, kernel: str = "chordal"):
    if kernel not in ("chordal", "wrapped"):
        raise ValueError(f"Unknown 2D kernel {kernel!r}; expected 'chordal' or 'wrapped'")
    key = (str(device), kernel)
    if key not in _LOCALIZATION_TABLE_CACHE:
        xy = _coords(torch.arange(GRID * GRID, device=device))
        d = periodic_distances(xy[:1], xy).reshape(GRID, GRID)
        if kernel == "chordal":
            d1 = torus_chordal_1d(GRID, device=device)[0]
            k_list = []
            for r in SCALES:
                k1 = gaspari_cohn(d1, r)
                k_list.append(k1[:, None] * k1[None, :])
            kernels = torch.stack(k_list)
        else:
            kernels = torch.stack([gaspari_cohn(d, r) for r in SCALES])
        _LOCALIZATION_TABLE_CACHE[key] = (d, kernels)
    return _LOCALIZATION_TABLE_CACHE[key]

def lookup(template,a,b):
    return template[(a[:,None]//GRID-b[None,:]//GRID)%GRID,(a[:,None]-b[None,:])%GRID]

def spatial_distances(idx_a,idx_b):
    return lookup(localization_tables(idx_a.device)[0],idx_a,idx_b)

def gc_cross_kernel(dist: torch.Tensor, radius: float, gamma: float,
                    channels_a: torch.Tensor, channels_b: torch.Tensor) -> torch.Tensor:
    cross = (channels_a[:, None] != channels_b[None, :]).to(dist.dtype)
    return gaspari_cohn(dist, radius) * (1.0 - (1.0 - gamma) * cross)


class LocalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode="circular"),
                                 nn.GroupNorm(8, out_channels), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FlowGCNetLoc(nn.Module):
    def __init__(self, hidden: int = 64, use_context: bool = True, multiscale: bool = True,
                 cross_var_decouple: bool = True):
        super().__init__()
        self.use_context, self.multiscale = use_context, multiscale
        self.cross_var_decouple = cross_var_decouple
        self.register_buffer("feature_mean", torch.zeros(10))
        self.register_buffer("feature_std", torch.ones(10))
        self.encoder = nn.Sequential(LocalBlock(10, hidden), LocalBlock(hidden, hidden),
                                     LocalBlock(hidden, hidden), LocalBlock(hidden, hidden), LocalBlock(hidden, 64))
        self.anchor = nn.Parameter(torch.zeros(2, 4, RANK_PER_SCALE))
        with torch.no_grad():
            for s, mag in enumerate((0.1, 0.7, 0.7, 0.1)):
                self.anchor[:, s, 0] = mag
        self.alpha_res = nn.Parameter(torch.tensor(0.2))
        nn.init.zeros_(self.encoder[-1].net[0].weight)
        nn.init.zeros_(self.encoder[-1].net[0].bias)

    def features(self, xb: torch.Tensor, ens: torch.Tensor) -> torch.Tensor:
        f = physical_features(xb, ens)
        return (f - self.feature_mean[None, :, None, None]) / self.feature_std[None, :, None, None].clamp_min(1e-6)

    def forward(self, xb: torch.Tensor, ens: torch.Tensor) -> torch.Tensor:
        b = xb.shape[0]
        if self.use_context:
            res = self.encoder(self.features(xb, ens)).view(b, 2, 4, 8, GRID, GRID)
            raw = self.anchor[None, ..., None, None] + self.alpha_res * res
        else:
            raw = self.anchor[None, ..., None, None].expand(b, -1, -1, -1, GRID, GRID)
        if not self.multiscale:
            single = raw[:, :, 2].clone()
            raw = torch.zeros_like(raw)
            raw[:, :, 2] = single
        if not self.cross_var_decouple:
            raw = raw[:, :1].expand(-1, 2, -1, -1, -1, -1)
        return F.normalize(raw.reshape(b, 2, 32, GRID, GRID), p=2, dim=2, eps=1e-8)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class UnconstrainedMLLoc(nn.Module):
    def __init__(self, hidden: int = 64, rank: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(LocalBlock(10, hidden), LocalBlock(hidden, hidden),
                                     LocalBlock(hidden, hidden), nn.Conv2d(hidden, 2 * rank, 1))
        self.register_buffer("feature_mean", torch.zeros(10))
        self.register_buffer("feature_std", torch.ones(10))
        self.rank = rank

    def embeddings(self, xb: torch.Tensor, ens: torch.Tensor, features_fn) -> Tuple[torch.Tensor, torch.Tensor]:
        f = features_fn(xb, ens)
        f = (f - self.feature_mean[None, :, None, None]) / self.feature_std[None, :, None, None].clamp_min(1e-6)
        e = self.encoder(f).view(xb.shape[0], 2, self.rank, GRID * GRID)
        return e[:, 0].transpose(1, 2), e[:, 1].transpose(1, 2)


from flowgc.features import physical_features


def pair_localization(u: torch.Tensor, idx_a: torch.Tensor, idx_b: torch.Tensor,
                      dist: torch.Tensor | None = None) -> torch.Tensor:
    uf = u[0].permute(0, 2, 3, 1).reshape(STATE_SIZE, 4, 8)
    _, kernels = localization_tables(u.device)
    spatial_a, spatial_b = idx_a % (GRID * GRID), idx_b % (GRID * GRID)
    out = torch.zeros((idx_a.numel(), idx_b.numel()), device=u.device, dtype=u.dtype)
    for s in range(len(SCALES)):
        kernel = lookup(kernels[s],spatial_a,spatial_b)
        out = out + (uf[idx_a, s] @ uf[idx_b, s].T) * kernel
    return out


def make_unconstrained_localization(ea: torch.Tensor, eb: torch.Tensor, idx_a: torch.Tensor,
                                    idx_b: torch.Tensor, radius: float = 22.0) -> torch.Tensor:
    # The ML embeddings are spatial (4096 locations); state indices also encode
    # the variable channel, so map them back to their periodic grid locations.
    spatial_a = idx_a % (GRID * GRID)
    spatial_b = idx_b % (GRID * GRID)
    raw = 0.5 * (ea[spatial_a] @ eb[spatial_b].T + eb[spatial_a] @ ea[spatial_b].T)
    w = torch.tanh(raw) * gaspari_cohn(spatial_distances(idx_a, idx_b), radius)
    return torch.where(idx_a[:, None] == idx_b[None, :], torch.ones_like(w), w)


def enkf_update(xb: torch.Tensor, ens: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                obs_std: torch.Tensor, method: str, u: torch.Tensor | None = None,
                radius: float = 8.0, gamma: float = 1.0, jitter: float = 1e-6,
                unconstrained: Tuple[torch.Tensor, torch.Tensor] | None = None,
                return_diag: bool = False) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    idx = torch.where(mask[0].reshape(-1) > 0.5)[0]
    if idx.numel() == 0:
        nan = torch.tensor(float("nan"), device=xb.device)
        return xb, {"lambda_min": nan, "schur_min": nan}
    k = ens.shape[1]
    an = ens[0].reshape(k, -1); an = an - an.mean(0, keepdim=True)
    hx = an[:, idx]; pyy = hx.T @ hx / (k - 1); pxy = an.T @ hx / (k - 1)
    states = torch.arange(STATE_SIZE, device=xb.device)
    d_oo = spatial_distances(idx, idx)
    d_go = spatial_distances(states, idx)
    ca, cg = idx // (GRID * GRID), states // (GRID * GRID)
    if method.startswith("GC"):
        loo = gc_cross_kernel(d_oo, radius, gamma, ca, ca)
        lgo = gc_cross_kernel(d_go, radius, gamma, cg, ca)
    elif method == "FlowGC":
        loo, lgo = pair_localization(u, idx, idx, d_oo), pair_localization(u, states, idx, d_go)
    elif method == "Unconstrained":
        ea, eb = unconstrained
        loo = make_unconstrained_localization(ea[0], eb[0], idx, idx)
        lgo = make_unconstrained_localization(ea[0], eb[0], states, idx)
    elif method == "Raw":
        loo, lgo = torch.ones_like(d_oo), torch.ones_like(d_go)
    else:
        raise ValueError(method)
    schur = loo * pyy
    if return_diag:
        eig_l = torch.linalg.eigvalsh(((loo + loo.T) * 0.5).double()).min()
        eig_s = torch.linalg.eigvalsh(((schur + schur.T) * 0.5).double()).min()
    r = obs_std[ca].square()
    base = schur + torch.diag(r)
    used_jitter = jitter
    try:
        w = torch.linalg.solve(base + used_jitter * torch.eye(idx.numel(), device=xb.device, dtype=xb.dtype),
                               (y - xb).reshape(-1)[idx])
    except RuntimeError:
        if method != "Unconstrained":
            raise
        solved = False
        for used_jitter in (1e-3, 1e-2):
            try:
                w = torch.linalg.solve(base + used_jitter * torch.eye(idx.numel(), device=xb.device, dtype=xb.dtype),
                                       (y - xb).reshape(-1)[idx])
                solved = True
                break
            except RuntimeError:
                continue
        if not solved:
            raise
    out = xb + ((lgo * pxy) @ w).view_as(xb)
    diag = {"lambda_min": eig_l.detach(), "schur_min": eig_s.detach(),
            "jitter_used": torch.tensor(used_jitter, device=xb.device)} if return_diag else {}
    return out, diag


def enkf_update_batch(xb: torch.Tensor, ens: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                      obs_std: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Batched FlowGC update for a common observation index set."""
    idx = torch.where(mask[0].reshape(-1) > 0.5)[0]
    k = ens.shape[1]
    an = ens.reshape(ens.shape[0], k, -1)
    an = an - an.mean(1, keepdim=True)
    hx = an[:, :, idx]
    pyy = torch.bmm(hx.transpose(1, 2), hx) / (k - 1)
    pxy = torch.bmm(an.transpose(1, 2), hx) / (k - 1)
    states = torch.arange(STATE_SIZE, device=xb.device)
    d_oo = spatial_distances(idx, idx)
    d_go = spatial_distances(states, idx)
    uf = u.permute(0, 1, 3, 4, 2).reshape(u.shape[0], STATE_SIZE, 4, 8)
    _, kernels = localization_tables(xb.device)
    spatial_idx = idx % (GRID * GRID)
    spatial_states = states % (GRID * GRID)
    loo = torch.zeros(u.shape[0], idx.numel(), idx.numel(), device=xb.device, dtype=xb.dtype)
    lgo = torch.zeros(u.shape[0], STATE_SIZE, idx.numel(), device=xb.device, dtype=xb.dtype)
    for s, radius in enumerate((4.0, 8.0, 14.0, 22.0)):
        loo = loo + torch.einsum("bmr,bnr->bmn", uf[:, idx, s], uf[:, idx, s]) * lookup(kernels[s],spatial_idx,spatial_idx)
        lgo = lgo + torch.einsum("bnr,bmr->bnm", uf[:, :, s], uf[:, idx, s]) * lookup(kernels[s],spatial_states,spatial_idx)
    schur = loo * pyy
    r = obs_std[idx // (GRID * GRID)].square()
    mat = schur + torch.diag(r).unsqueeze(0) + 1e-6 * torch.eye(idx.numel(), device=xb.device).unsqueeze(0)
    w = torch.linalg.solve(mat, (y - xb).reshape(xb.shape[0], -1)[:, idx].unsqueeze(-1)).squeeze(-1)
    return xb + torch.bmm(lgo * pxy, w.unsqueeze(-1)).squeeze(-1).view_as(xb)


def algebra_self_test(device: torch.device) -> Dict[str, float]:
    torch.manual_seed(917)
    p = torch.stack((torch.randint(0, GRID, (512,), device=device),
                     torch.randint(0, GRID, (512,), device=device)), -1).float()
    dd = periodic_distances(p, p)
    g = F.normalize(torch.randn(512, 4 * 8, device=device), dim=-1).view(512, 4, 8)
    lam = sum((g[:, s] @ g[:, s].T) * gaspari_cohn(dd, r) for s, r in enumerate(SCALES))
    de = (lam.diag() - 1).abs().max().item()
    ml = torch.linalg.eigvalsh(((lam + lam.T) * 0.5).double()).min().item()
    fm = lam[dd > 44].abs().max().item()
    a = torch.randn(512, 24, device=device); cov = a @ a.T
    ms = torch.linalg.eigvalsh(((lam * cov + (lam * cov).T) * 0.5).double()).min().item()
    assert ml >= -1e-6, f"localization PSD failure: {ml}"
    assert de < 1e-6, f"unit diagonal failure: {de}"
    assert fm == 0.0, f"compact support failure: {fm}"
    assert ms >= -1e-6, f"Schur PSD failure: {ms}"
    return {"lambda_min": ml, "diag_error": de, "far_abs_max": fm, "schur_min": ms}


def physical_features_v2(xb, ens):
    f = physical_features(xb, ens)
    es = ens.std(dim=1, unbiased=False)
    es_rel = torch.log((es / es.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)).clamp_min(1e-2))
    return torch.cat((f[:, :8], es_rel), dim=1)


class FlowGCNetLocV2(FlowGCNetLoc):
    def features(self, xb, ens):
        f = physical_features_v2(xb, ens)
        return (f - self.feature_mean[None, :, None, None]) / self.feature_std[None, :, None, None].clamp_min(1e-6)
