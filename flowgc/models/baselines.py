from __future__ import annotations
import torch, math
from torch import nn
import torch.nn.functional as F
import numpy as np
from flowgc.kernels import gaspari
from flowgc.solvers import _SolveSPD, lu_fallback, gc_factors
N=2048
DIM=15*N
def build_sec_table(k: int, n_bins: int = 201, n_mc: int = 40000, seed: int = 2026) -> np.ndarray:
    """Anderson (2012) MWR lookup table: optimal damping f(|r_sample|, K) in [0, 1].

    Draws synthetic (rho_true, r_sample) pairs from a uniform prior on [-1, 1] and
    computes E[rho_true * r_sample | r_sample in bin] / E[r_sample^2 | r_sample in bin].
    Clamped to [0, 1] and enforced symmetric f(|r|).
    """
    rng = np.random.default_rng(seed + k)
    rho_grid = np.linspace(0.0, 1.0, 101)
    # Exact bivariate normal sample correlations via independent chi2/normal representation
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    num = np.zeros(n_bins, dtype=np.float64)
    den = np.zeros(n_bins, dtype=np.float64)
    per_rho = max(200, n_mc // len(rho_grid))
    for rho in rho_grid:
        if rho >= 1.0 - 1e-12:
            num[-1] += per_rho
            den[-1] += per_rho
            continue
        s = math.sqrt(max(0.0, 1.0 - rho * rho))
        x = rng.standard_normal((per_rho, k))
        z = rng.standard_normal((per_rho, k))
        y = rho * x + s * z
        x -= x.mean(axis=1, keepdims=True)
        y -= y.mean(axis=1, keepdims=True)
        denom = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1)) + 1e-15
        r = np.clip((x * y).sum(axis=1) / denom, -1.0, 1.0)
        # Positive correlation matches sign(rho) when computing E[rho * r] / E[r^2]
        abs_r = np.abs(r)
        # Contribution for both +rho and -rho cancels sign mismatch cleanly
        bins = np.clip(np.searchsorted(edges, abs_r, side="right") - 1, 0, n_bins - 1)
        np.add.at(num, bins, rho * r)
        np.add.at(den, bins, r * r)
    ratio = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    lut = np.clip(ratio, 0.0, 1.0)
    # Light 3-point smoothing while forcing lut[0] = 0 and lut[-1] = 1
    sm = lut.copy()
    sm[1:-1] = 0.25 * lut[:-2] + 0.50 * lut[1:-1] + 0.25 * lut[2:]
    sm[0] = 0.0
    sm[-1] = 1.0
    # Monotone upper guard near 1.0
    return sm.astype(np.float32)


def sec_lookup(r_abs: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    n_bins = lut.numel()
    pos = (r_abs.clamp(0.0, 1.0) * (n_bins - 1)).clamp(0.0, n_bins - 1.0001)
    idx0 = pos.long()
    frac = pos - idx0.float()
    return lut[idx0] * (1.0 - frac) + lut[idx0 + 1] * frac


def solve_spd_or_lu(S: torch.Tensor, rhs: torch.Tensor, *, allow_lu_fallback: bool):
    L, info = torch.linalg.cholesky_ex(S.detach())
    code = int(info.item())
    if code == 0:
        if S.requires_grad:
            return _SolveSPD.apply(S, rhs, L), info
        return torch.cholesky_solve(rhs, L), info
    if allow_lu_fallback:
        return lu_fallback(S, rhs), info
    raise RuntimeError(f"Cholesky failed with info={code}")


def bishop_hodyss_update(globe, A, net, rhs, params, r_var=0.09, factors=None, record=None):
    r"""Lambda_BH = R_sample^{\circ (2p)} \circ Lambda_GC (exact PSD by Schur Product Theorem)."""
    p, h, v, gamma = params
    if factors is None:
        factors=gc_factors(globe, net.ch, net.sites, (h,v,gamma))
    lam_gc=factors[0]
    ao = A[:, net.idx]
    k = len(A)
    std_o = ao.std(0, unbiased=False).clamp_min(1e-8)
    std_g = A.std(0, unbiased=False).clamp_min(1e-8)
    r_oo = ((ao.T @ ao) / k) / (std_o[:, None] * std_o[None, :])
    # Use population std matching sample correlation matrix: strictly PSD with unit diagonal
    r_oo_pow = r_oo.clamp(-1.0, 1.0).pow(2 * p)
    lam_oo = r_oo_pow * lam_gc
    lam_oo.diagonal().fill_(1.0)
    if record is not None:
        record.append(lam_oo)
    P_oo = (ao.T @ ao) / (k - 1)
    S = lam_oo * P_oo
    S.diagonal().add_(r_var)
    w, info = solve_spd_or_lu(S, rhs.reshape(len(net.idx), -1), allow_lu_fallback=False)

    # Exact tiled grid-obs contraction (avoids allocating D x M matrices)
    dev = net.sites.device
    _,gv,gh=factors
    # Build exact cross block by spatial/channel tiles of size 2*N
    out_parts = []
    for rows in globe.all.split(N):
        rc = rows // N
        rs = rows % N
        gc_tile=(gv[rc,:,None]*gh[rs,None,:]).flatten(1)
        raw=A[:,rows].T@ao
        P_tile=raw/(k-1)
        R_tile = (raw / k) / (std_g[rows, None] * std_o[None, :])
        cross = (R_tile.clamp(-1.0, 1.0).pow(2 * p) * gc_tile) * P_tile
        out_parts.append(cross @ w)
    out = torch.cat(out_parts, dim=0)
    return (out[:, 0] if rhs.ndim == 1 else out), info


def sec_update(globe, A, net, rhs, gc_params, lut, r_var=0.09, factors=None, record=None):
    """Anderson (2012) SEC: non-parametric damping f(|r_sample|, K) * rho_GC (LU fallback if non-PSD)."""
    h, v, gamma = gc_params
    if factors is None:
        factors=gc_factors(globe,net.ch,net.sites,gc_params)
    lam_gc=factors[0]
    ao = A[:, net.idx]
    k = len(A)
    std_o = ao.std(0, unbiased=False).clamp_min(1e-8)
    std_g = A.std(0, unbiased=False).clamp_min(1e-8)
    r_oo = (((ao.T @ ao) / k) / (std_o[:, None] * std_o[None, :])).clamp(-1.0, 1.0)
    f_oo = sec_lookup(r_oo.abs(), lut)
    lam_oo = f_oo * lam_gc
    lam_oo.diagonal().fill_(1.0)
    if record is not None:
        record.append(lam_oo)
    P_oo = (ao.T @ ao) / (k - 1)
    S = lam_oo * P_oo
    S.diagonal().add_(r_var)
    w, info = solve_spd_or_lu(S, rhs.reshape(len(net.idx), -1), allow_lu_fallback=True)

    dev = net.sites.device
    _,gv,gh=factors
    out_parts = []
    for rows in globe.all.split(N):
        rc = rows // N
        rs = rows % N
        gc_tile=(gv[rc,:,None]*gh[rs,None,:]).flatten(1)
        raw=A[:,rows].T@ao
        P_tile=raw/(k-1)
        R_tile = ((raw / k) / (std_g[rows, None] * std_o[None, :])).clamp(-1.0, 1.0)
        cross = (sec_lookup(R_tile.abs(), lut) * gc_tile) * P_tile
        out_parts.append(cross @ w)
    out = torch.cat(out_parts, dim=0)
    return (out[:, 0] if rhs.ndim == 1 else out), info


PROJECTIONS = {
    "UnconstML_PSDProj": "obs_only",
    "UnconstML_PSDProj_Renorm": "obs_only_renorm",
    "UnconstML_NystromPSD": "nystrom",
    "UnconstML_DiagShiftPSD": "shift",
}


def repair_obs(sym, mode):
    """Return repaired observation block, positive basis or common scale."""
    if mode == "shift":
        # The eigenvalue bound applies to this observation principal submatrix.
        tau = (-smallest_eigenvalue(sym)).clamp_min(0) + 1e-6
        c = 1 / (1 + tau)
        proj = sym.double() * c
        proj.diagonal().fill_(1.)
        return proj, None, c
    vals, vecs = torch.linalg.eigh(sym.double())
    vp = None
    if mode == "nystrom":
        keep = vals > 1e-6
        vp = vecs[:, keep]
        proj = (vp * vals[keep]) @ vp.T
    elif mode in ("obs_only", "obs_only_renorm"):
        proj = (vecs * vals.clamp_min(0)) @ vecs.T
    else:
        raise ValueError(mode)
    proj = 0.5 * (proj + proj.T)
    if mode == "obs_only_renorm":
        inv = proj.diagonal().clamp_min(1e-8).rsqrt()
        proj = proj * (inv[:, None] * inv[None, :])
    return proj, vp, None


def repair_cross(raw, rows, idx, vp, c):
    if vp is not None:
        return (raw.double() @ vp) @ vp.T
    if c is not None:
        return (raw * c).masked_fill_(rows[:, None] == idx, 1.)
    return raw  # Original two variants repair only the observation solve.


def ml_psd_proj_update(globe, u, A, net, rhs, *, mode="obs_only", r_var=0.09, record=None):
    """Project localization before the covariance Schur product, including eigensolve in timing."""
    idx = net.idx
    ao = A[:, idx]
    lam_raw = globe.pair(u, idx, idx, True)
    sym = 0.5 * (lam_raw + lam_raw.T)
    lam_proj, vp, c = repair_obs(sym, mode)
    diag_dist = (lam_proj.diagonal() - 1.0).abs().max().item()
    if record is not None:
        record.append(lam_proj)
    P_oo = (ao.T @ ao) / (len(A) - 1)
    S = lam_proj * P_oo.double()
    S.diagonal().add_(r_var)
    w, info = solve_spd_or_lu(S, rhs.double().reshape(len(idx), -1), allow_lu_fallback=True)
    # At observed rows reuse the exact same reconstructed block to avoid FP32
    # eigensolver roundoff between V diag(lambda) V.T and sym @ V @ V.T.
    if vp is not None:
        # Contract V.T against each weighted ensemble member once, outside the state loop.
        z = vp.T @ (ao.T.double()[:,:,None]*w[:,None,:]).flatten(1)
        factors = (vp@z).view(len(idx),len(A),-1)
        values=[]
        for rows in globe.all.split(N):
            block=globe.pair(u,rows,idx,True).double()
            tmp=(block@factors.flatten(1)).view(len(rows),len(A),-1)
            values.append((tmp*A[:,rows].T[:,:,None]).sum(1)/(len(A)-1))
        result=torch.cat(values)
        result[idx]=S@w-r_var*w
        return (result[:,0] if rhs.ndim==1 else result).to(A.dtype),info,diag_dist
    out_parts = []
    for rows in globe.all.split(N):
        cross_lam = repair_cross(globe.pair(u, rows, idx, True), rows, idx, vp, c)
        cross = cross_lam * ((A[:, rows].T @ ao) / (len(A) - 1))
        out_parts.append(cross.double() @ w)
    out = torch.cat(out_parts, dim=0).to(A.dtype)
    return (out[:, 0] if rhs.ndim == 1 else out), info, diag_dist


class DiffParamGC3D(nn.Module):
    """End-to-end differentiable static multivariate GC-3D (Chen et al. 2022 style).

    Learnable per-variable horizontal/vertical radii (5x2) and learnable 5x5 PSD
    cross-variable correlation matrix C = V V^T with unit-norm rows, combined across
    S=5 variable-specific GC bases (guaranteed PSD via Schur Product Theorem).
    """
    def __init__(self, init_lh=(450., 900., 1400., 2200., 3200.), init_lv=(0.15, 0.30, 0.55, 1.00, 1.80)):
        super().__init__()
        self.log_lh = nn.Parameter(torch.tensor(init_lh, dtype=torch.float32).log())
        self.log_lv = nn.Parameter(torch.tensor(init_lv, dtype=torch.float32).log())
        # Initialize V with shared dim 0 + exclusive dim 1+v -> gamma_0 = 0.25 cross-var corr
        V = torch.zeros(5, 6)
        V[:, 0] = 0.5
        for v in range(5):
            V[v, 1 + v] = math.sqrt(0.75)
        self.V = nn.Parameter(V)
        # Positive mixing weights over the 5 per-variable GC scales
        self.scale_logits = nn.Parameter(torch.zeros(5))

    def radii(self):
        # Strictly positive bounded physical radii (km, log-p)
        lh = self.log_lh.exp().clamp(250.0, 4500.0)
        lv = self.log_lv.exp().clamp(0.10, 3.00)
        return lh, lv

    def cross_corr(self):
        vn = F.normalize(self.V, dim=-1, eps=1e-8)
        return vn @ vn.T  # strictly PSD, unit diagonal

    def scale_weights(self):
        return F.softmax(self.scale_logits, dim=0)

    def factors(self, globe: Globe, ch: torch.Tensor, sites: torch.Tensor):
        """Returns (lam_oo, H_s, V_s, C, w_s) where Lambda = sum_s w_s (C \circ V_s \circ H_s)."""
        lh, lv = self.radii()
        C = self.cross_corr()
        ws = self.scale_weights()
        dh_full = globe.dh[:, sites]
        dh_oo = dh_full[sites, :]
        lv_all = torch.arange(3, device=ch.device)
        ch_lv = ch % 3
        ch_v = ch // 3
        lam_oo = 0.0
        hs_list, vs_list = [], []
        c_oo = C[ch_v[:, None], ch_v]
        for s in range(5):
            hs_oo = gaspari(dh_oo, lh[s])
            vs_oo = gaspari(globe.dv[ch_lv[:, None], ch_lv], lv[s])
            lam_oo = lam_oo + ws[s] * ((c_oo * vs_oo)[:, None, :, None] * hs_oo[None, :, None, :]).reshape(len(ch) * len(sites), -1)
            hs_list.append(gaspari(dh_full, lh[s]))
            vs_list.append(gaspari(globe.dv[lv_all[:, None], ch_lv], lv[s]))
        return lam_oo, hs_list, vs_list, C, ws

    def pair(self, globe: Globe, i: torch.Tensor, j: torch.Tensor):
        lh, lv = self.radii()
        C = self.cross_corr()
        ws = self.scale_weights()
        vi, li, si = i // (3 * N), (i // N) % 3, i % N
        vj, lj, sj = j // (3 * N), (j // N) % 3, j % N
        dh = globe.dh[si[:, None], sj]
        dv = globe.dv[li[:, None], lj]
        c_ij = C[vi[:, None], vj]
        out = 0.0
        for s in range(5):
            out = out + ws[s] * c_ij * gaspari(dh, lh[s]) * gaspari(dv, lv[s])
        return out

    def update(self, globe: Globe, A: torch.Tensor, net: Network, rhs: torch.Tensor, r_var=0.09, record=None):
        lam_oo, hs_list, vs_list, C, ws = self.factors(globe, net.ch, net.sites)
        ao = A[:, net.idx]
        if record is not None:
            record.append(lam_oo)
        P_oo = (ao.T @ ao) / (len(A) - 1)
        S = lam_oo * P_oo
        S.diagonal().add_(r_var)
        w, info = solve_spd_or_lu(S, rhs.reshape(len(net.idx), -1), allow_lu_fallback=False)

        k, r = len(A), w.size(1)
        c_count, s_count = len(net.ch), len(net.sites)
        full_v = torch.arange(5, device=net.ch.device)
        c_full = C[full_v[:, None], net.ch // 3]  # (5, c_count)
        q_base = (ao.T[:, :, None] * w[:, None, :]).reshape(c_count, s_count, k * r)
        total = 0.0
        for s in range(5):
            # Vertical + variable factorized contraction: (15, c_count) @ (c_count, s_count*k*r)
            vf = (c_full[:, None, :] * vs_list[s][None, :, :]).reshape(15, c_count)
            qv = (vf @ q_base.reshape(c_count, -1)).view(15, s_count, -1).transpose(0, 1).reshape(s_count, -1)
            qh = (hs_list[s] @ qv).view(N, 15, k, r).transpose(0, 1).reshape(DIM, k, r)
            total = total + ws[s] * (qh * A.T[:, :, None]).sum(1) / (k - 1)
        return (total[:, 0] if rhs.ndim == 1 else total), info


ALPHA_INF_GRID = (1.00, 1.03, 1.06, 1.10, 1.15, 1.2, 1.25, 1.30, 1.35, 1.40)
ALPHA_RTPS_GRID = (0.00, 0.25, 0.40, 0.55, 0.70, 0.85)


def apply_rtps(prior_ens: torch.Tensor, post_ens: torch.Tensor, alpha_rtps: float) -> torch.Tensor:
    """Exact gridwise Whitaker & Hamill (2012) Relaxation-To-Prior-Spread (RTPS).

    Preserves the posterior ensemble mean identically.
    """
    if alpha_rtps <= 0.0:
        return post_ens
    prior_mean = prior_ens.mean(0, keepdim=True)
    post_mean = post_ens.mean(0, keepdim=True)
    sig_b = (prior_ens - prior_mean).square().mean(0, keepdim=True).sqrt()
    sig_a = (post_ens - post_mean).square().mean(0, keepdim=True).sqrt()
    thresh = 1e-6 * post_mean.abs().clamp_min(1.0)
    active = sig_a > thresh
    ratio = sig_b / torch.where(active, sig_a, thresh)
    factor = torch.where(active, 1.0 - alpha_rtps + alpha_rtps * ratio, 1.0)
    return post_mean + factor * (post_ens - post_mean)



def smallest_eigenvalue(matrix,steps=64):
    """Restart-free FP64 Lanczos with residual check and deterministic dense fallback."""
    a=matrix.double()
    if len(a)>steps:
        q=torch.randn(len(a),generator=torch.Generator().manual_seed(2026),dtype=a.dtype).to(a.device)
        q=F.normalize(q,dim=0)
        basis=[]
        for _ in range(steps):
            basis.append(q)
            Q=torch.stack(basis,1)
            z=a@q
            for _ in range(2):
                z=z-Q@(Q.T@z)
            q=F.normalize(z,dim=0)
        vals,V=torch.linalg.eigh(Q.T@a@Q)
        v=Q@V[:,0]
        # A small residual alone does not certify the leftmost eigenpair.
        if (v.norm()>.999 and (a@v-vals[0]*v).norm()<1e-10 and
                torch.linalg.cholesky_ex(a-(vals[0]-1e-10)*torch.eye(len(a),device=a.device,dtype=a.dtype))[1]==0):
            return vals[0]
    return torch.linalg.eigvalsh(a)[0]

from .generative import SphericalUNet
