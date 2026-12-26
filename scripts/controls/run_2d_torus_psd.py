"""Experiment B3: 2D Moist-QG unconditionally PSD S^1 x S^1 chordal product kernel.

Replaces wrapped Euclidean periodic distance with:
    d_{S^1}(u, v) = (W / pi) * |sin(pi * (u - v) / W)|
    k_s^{T^2}((y_a, x_a), (y_b, x_b)) = rho_GC(d_{S^1}(y_a, y_b) / L_s) * rho_GC(d_{S^1}(x_a, x_b) / L_s)
which is unconditionally PSD on the discrete 2D torus for EVERY radius L_s > 0
by Schoenberg (1942) + Gneiting (2013) + Schur Product Theorem (1911).

Strictly read-only access to diagnostics/outputs/ and verification/outputs/.
Writes ONLY under <out>/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import argparse

parser = argparse.ArgumentParser(description="2D Moist-QG unconditionally PSD S^1 x S^1 chordal product kernel.")
parser.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing diagnostics/ and verification/.")
parser.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/revision_controls/outputs).")
_ARGS, _ = parser.parse_known_args()
ROOT = _ARGS.root.resolve()
OUT = (_ARGS.out if _ARGS.out is not None else ROOT / "revision_controls" / "outputs").resolve()
OUT_JSON = OUT / "b3_2d_torus_psd_metrics.json"
CKPT_PATH = OUT / "b3_flowgc_torus_chordal.pt"

sys.path.insert(0, str(ROOT / "diagnostics"))
sys.path.insert(0, str(ROOT / "verification"))
from flowgc_models import (  # noqa: E402
    FlowGCNetLoc,
    GRID,
    SCALES,
    STATE_SIZE,
    _coords,
    enkf_update as orig_enkf_update,
    gaspari_cohn,
    periodic_distances,
    physical_features,
)
from run_flowgc_benchmark import (  # noqa: E402
    build_test_observations,
    normalized_rmse,
    sample_observations,
    set_feature_stats,
    tv_penalty,
)

DEVICE = torch.device("cuda")
SEED = 2026


def s1_chordal_dist_1d(n: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(n, device=device, dtype=torch.float64)
    diff = (idx[:, None] - idx[None, :]).abs()
    return (n / np.pi) * torch.sin(np.pi * diff / n).abs()


def build_torus_chordal_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (S=4, 4096, 4096) FP32 kernels and (4096, 4096) S1xS1 distance matrix."""
    d1 = s1_chordal_dist_1d(GRID, device)
    ys = torch.arange(GRID, device=device).repeat_interleave(GRID)
    xs = torch.arange(GRID, device=device).repeat(GRID)
    kernels = torch.empty((len(SCALES), GRID * GRID, GRID * GRID), device=device, dtype=torch.float32)
    for si, L in enumerate(SCALES):
        k1 = gaspari_cohn(d1, float(L)).float()
        # Separable Kronecker product k1(y_a, y_b) * k1(x_a, x_b)
        k2 = k1[ys[:, None], ys[None, :]] * k1[xs[:, None], xs[None, :]]
        kernels[si] = k2
    d_torus = torch.sqrt(d1[ys[:, None], ys[None, :]].square() + d1[xs[:, None], xs[None, :]].square()).float()
    return kernels, d_torus


def full_grid_fft_audit(device: torch.device) -> dict:
    """Exact 2D FFT eigenvalues on the full 64x64 torus for both kernels."""
    yy, xx = torch.meshgrid(
        torch.arange(GRID, device=device, dtype=torch.float64),
        torch.arange(GRID, device=device, dtype=torch.float64),
        indexing="ij",
    )
    dy_wrap = torch.minimum(yy, GRID - yy)
    dx_wrap = torch.minimum(xx, GRID - xx)
    d_wrap = torch.sqrt(dy_wrap.square() + dx_wrap.square())
    dy_ch = (GRID / np.pi) * torch.sin(np.pi * yy / GRID).abs()
    dx_ch = (GRID / np.pi) * torch.sin(np.pi * xx / GRID).abs()

    wrapped_min = {}
    chordal_min = {}
    chordal_support_info = {}
    for L in SCALES:
        kw = gaspari_cohn(d_wrap, float(L)).double()
        ew = torch.fft.fft2(kw).real
        wrapped_min[f"L={int(L)}"] = float(ew.min().item())

        kc = (gaspari_cohn(dy_ch, float(L)) * gaspari_cohn(dx_ch, float(L))).double()
        ec = torch.fft.fft2(kc).real
        chordal_min[f"L={int(L)}"] = float(ec.min().item())
        assert chordal_min[f"L={int(L)}"] >= -1e-10, f"Chordal torus kernel NOT PSD at L={L}: {chordal_min}"
        # Compare 1D half-support in grid cells for reporting.
        row = kc[0]
        nz = int((row > 0).sum().item())
        chordal_support_info[f"L={int(L)}_nonzero_1d_cells"] = nz

    return {
        "wrapped_euclidean_fft_lambda_min": wrapped_min,
        "s1_chordal_product_fft_lambda_min": chordal_min,
        "chordal_support_info": chordal_support_info,
        "all_chordal_scales_strictly_psd": all(v >= -1e-10 for v in chordal_min.values()),
    }


def algebra_self_test_chordal(kernels: torch.Tensor, device: torch.device) -> dict:
    torch.manual_seed(917)
    nodes = torch.randint(0, STATE_SIZE, (512,), device=device)
    sp = nodes % (GRID * GRID)
    g = F.normalize(torch.randn(512, 4 * 8, device=device), dim=-1).view(512, 4, 8)
    lam = sum((g[:, s] @ g[:, s].T) * kernels[s, sp[:, None], sp[None, :]] for s in range(len(SCALES)))
    de = float((lam.diag() - 1).abs().max().item())
    ml = float(torch.linalg.eigvalsh((lam + lam.T).double() * 0.5).min().item())
    a = torch.randn(512, 24, device=device, dtype=torch.float64)
    ms = float(torch.linalg.eigvalsh((lam.double() * (a @ a.T) + (lam.double() * (a @ a.T)).T) * 0.5).min().item())
    assert ml >= -1e-6 and ms >= -1e-6 and de < 1e-6, (ml, ms, de)
    return {"lambda_min": ml, "schur_min": ms, "diag_error": de}


def pair_loc_custom(u: torch.Tensor, idx_a: torch.Tensor, idx_b: torch.Tensor, kernels: torch.Tensor) -> torch.Tensor:
    uf = u[0].permute(0, 2, 3, 1).reshape(STATE_SIZE, 4, 8)
    sa, sb = idx_a % (GRID * GRID), idx_b % (GRID * GRID)
    out = torch.zeros((idx_a.numel(), idx_b.numel()), device=u.device, dtype=u.dtype)
    for s in range(len(SCALES)):
        out = out + (uf[idx_a, s] @ uf[idx_b, s].T) * kernels[s, sa[:, None], sb[None, :]]
    return out


def gc_cross_chordal(d1: torch.Tensor, radius: float, gamma: float, idx_a: torch.Tensor, idx_b: torch.Tensor) -> torch.Tensor:
    k1 = gaspari_cohn(d1, float(radius)).float()
    n = GRID * GRID
    ya, xa = (idx_a % n) // GRID, (idx_a % n) % GRID
    yb, xb = (idx_b % n) // GRID, (idx_b % n) % GRID
    ca, cb = idx_a // n, idx_b // n
    cross = (ca[:, None] != cb[None, :]).float()
    return k1[ya[:, None], yb[None, :]] * k1[xa[:, None], xb[None, :]] * (1.0 - (1.0 - gamma) * cross)


def enkf_update_chordal(
    xb, ens, y, mask, obs_std, method, kernels, d1,
    u=None, radius=8.0, gamma=1.0, jitter=1e-6, return_diag=False,
):
    idx = torch.where(mask[0].reshape(-1) > 0.5)[0]
    k = ens.shape[1]
    an = ens[0].reshape(k, -1)
    an = an - an.mean(0, keepdim=True)
    hx = an[:, idx]
    pyy = hx.T @ hx / (k - 1)
    pxy = an.T @ hx / (k - 1)
    states = torch.arange(STATE_SIZE, device=xb.device)
    if method == "FlowGC":
        loo = pair_loc_custom(u, idx, idx, kernels)
        lgo = pair_loc_custom(u, states, idx, kernels)
    elif method == "GC":
        loo = gc_cross_chordal(d1, radius, gamma, idx, idx)
        lgo = gc_cross_chordal(d1, radius, gamma, states, idx)
    else:
        raise ValueError(method)
    schur = loo * pyy
    if return_diag:
        eig_l = torch.linalg.eigvalsh((loo + loo.T).double() * 0.5).min()
        eig_s = torch.linalg.eigvalsh((schur + schur.T).double() * 0.5).min()
    r = obs_std[idx // (GRID * GRID)].square()
    base = schur + torch.diag(r) + jitter * torch.eye(idx.numel(), device=xb.device, dtype=xb.dtype)
    L, info = torch.linalg.cholesky_ex(base)
    assert info.item() == 0, f"Cholesky failure in {method}: info={info.item()}"
    rhs = ((y - xb).reshape(-1)[idx]).unsqueeze(-1)
    w = torch.cholesky_solve(rhs, L).squeeze(-1)
    out = xb + ((lgo * pxy) @ w).view_as(xb)
    diag = {"lambda_min": float(eig_l.item()), "schur_min": float(eig_s.item()),
            "diag_error": float((loo.diag() - 1).abs().max().item())} if return_diag else {}
    return out, diag


def cov_penalty_custom(u, ens8, ens24, std, kernels):
    d = torch.randint(0, STATE_SIZE, (256,), device=DEVICE)
    k8 = ens8[0].reshape(8, -1); k8 = k8 - k8.mean(0, keepdim=True)
    k24 = ens24[0].reshape(24, -1); k24 = k24 - k24.mean(0, keepdim=True)
    a8, a24 = k8[:, d], k24[:, d]
    p8, p24 = a8.T @ a8 / 7, a24.T @ a24 / 23
    loc = pair_loc_custom(u, d, d, kernels)
    ch_std = std.reshape(2)[d // (GRID * GRID)]
    scale = (ch_std[:, None] * ch_std[None, :]).clamp_min(1e-6)
    return ((loc * p8 - p24) / scale).square().mean()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("Interpreter=" + sys.executable, torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    data = torch.load(ROOT / "diagnostics" / "outputs" / "moist_qg_data.pt", map_location="cpu", weights_only=True)
    pool = torch.load(ROOT / "verification" / "outputs" / "loc_trainval_ens.pt", map_location="cpu", weights_only=True)
    std = data["std"].to(DEVICE)
    obs_std = (0.15 * data["dx_std"].view(2)).to(DEVICE)
    test_obs = build_test_observations(data, obs_std)
    xt, xb, masks_b, masks_p, y = test_obs
    ens_test = data["enkf_ensembles"][:20]

    # Sanity check: sealed FlowGC_NetLoc.pt reproduces Table 1 K=8 (0.13203) under wrapped Euclidean!
    m_seal = FlowGCNetLoc().to(DEVICE).eval()
    ck_seal = torch.load(ROOT / "verification" / "outputs" / "FlowGC_NetLoc.pt", map_location=DEVICE, weights_only=True)
    m_seal.load_state_dict(ck_seal["model"])
    with torch.no_grad():
        preds_s = [orig_enkf_update(xb[i:i+1], ens_test[i:i+1, :8].to(DEVICE, dtype=torch.float32),
                                    y[i:i+1], masks_b[i:i+1], obs_std, "FlowGC",
                                    u=m_seal(xb[i:i+1], ens_test[i:i+1, :8].to(DEVICE, dtype=torch.float32)))[0]
                   for i in range(20)]
        s_res = normalized_rmse(torch.cat(preds_s), xt, std)
    diff_seal = abs(s_res["combined_norm_rmse"] - 0.13203)
    print(f"[sanity wrapped] sealed K=8 Both NRMSE={s_res['combined_norm_rmse']:.5f} (diff vs 0.13203: {diff_seal:.2e})", flush=True)
    assert diff_seal < 1e-4, f"Test-mask sanity mismatch: {s_res['combined_norm_rmse']}"
    del m_seal, ck_seal

    # Step 1: Full-grid 2D FFT spectral audit + 512-node Schur-Gram self-test.
    fft_audit = full_grid_fft_audit(DEVICE)
    print("[FFT audit] wrapped:", fft_audit["wrapped_euclidean_fft_lambda_min"], flush=True)
    print("[FFT audit] chordal:", fft_audit["s1_chordal_product_fft_lambda_min"], flush=True)
    kernels, _ = build_torus_chordal_tables(DEVICE)
    d1 = s1_chordal_dist_1d(GRID, DEVICE)
    alg_test = algebra_self_test_chordal(kernels, DEVICE)
    print(f"[algebra chordal] {alg_test}", flush=True)

    # Step 2: Validation-only GC-1999 CrossTuned re-tuned under the S1xS1 chordal product kernel.
    gc_chordal = {}
    val = pool["val"]
    with torch.no_grad():
        for k in (8, 32, 64):
            best = (float("inf"), None, None)
            for radius in (4, 6, 8, 10, 12, 14, 16, 20, 24):
                for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
                    scores = []
                    gen = torch.Generator(device=DEVICE).manual_seed(6100 + k)
                    for ix in range(60):
                        xbi, ti = val["background"][ix:ix+1].to(DEVICE), val["truth"][ix:ix+1].to(DEVICE)
                        ei = val["ensemble"][ix:ix+1, :k].to(DEVICE, dtype=torch.float32)
                        yi, mi = sample_observations(ti, obs_std, True, gen)
                        p, _ = enkf_update_chordal(xbi, ei, yi, mi, obs_std, "GC", kernels, d1, radius=radius, gamma=gamma)
                        scores.append(0.5 * (((p - ti) / std.view(1, 2, 1, 1)).square().mean((2, 3)).sum(1)).item())
                    sc = float(np.mean(scores))
                    if sc < best[0]:
                        best = (sc, radius, gamma)
            gc_chordal[str(k)] = {"val_score": best[0], "radius": best[1], "gamma": best[2]}
            print(f"[GC chordal tune] K={k} radius={best[1]} gamma={best[2]} val={best[0]:.5f}", flush=True)

    # Step 3: Train identical 154,241-param FlowGCNetLoc under S1xS1 chordal product kernel (45 epochs).
    torch.manual_seed(SEED)
    model = FlowGCNetLoc().to(DEVICE)
    if CKPT_PATH.exists():
        ck = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ck["model"])
        best_val, best_ep = ck["val_score"], ck["epoch"]
        print(f"[FlowGC chordal] resumed ep={best_ep} val={best_val:.5f}", flush=True)
    else:
        set_feature_stats(model, pool)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
        train = pool["train"]
        best_val, best_ep = float("inf"), 0
        for ep in range(45):
            order = torch.randperm(400).tolist()
            losses = []
            for start in range(0, 400, 8):
                bidx = order[start:start + 8]
                xb_b = train["background"][bidx].to(DEVICE)
                tr_b = train["truth"][bidx].to(DEVICE)
                p24 = train["ensemble"][bidx].to(DEVICE, dtype=torch.float32)
                sels = torch.stack([torch.randperm(24, device=DEVICE)[:8] for _ in bidx])
                ens8 = torch.gather(p24, 1, sels[:, :, None, None, None].expand(-1, -1, 2, 64, 64))
                yb, mb = sample_observations(tr_b, obs_std, True)
                yp = yb.clone(); mp = mb.clone(); mp[:, 1] = 0
                opt.zero_grad(set_to_none=True)
                u = model(xb_b, ens8)
                br, pr, cr = [], [], []
                for bi in range(len(bidx)):
                    b_i, _ = enkf_update_chordal(xb_b[bi:bi+1], ens8[bi:bi+1], yb[bi:bi+1], mb[bi:bi+1], obs_std, "FlowGC", kernels, d1, u=u[bi:bi+1])
                    p_i, _ = enkf_update_chordal(xb_b[bi:bi+1], ens8[bi:bi+1], yp[bi:bi+1], mp[bi:bi+1], obs_std, "FlowGC", kernels, d1, u=u[bi:bi+1])
                    br.append(b_i); pr.append(p_i)
                    cr.append(cov_penalty_custom(u[bi:bi+1], ens8[bi:bi+1], p24[bi:bi+1], std, kernels))
                both = torch.cat(br); psi = torch.cat(pr); cov = torch.stack(cr).mean()
                eb = (both - tr_b) / std.view(1, 2, 1, 1)
                ep_ = (psi - tr_b) / std.view(1, 2, 1, 1)
                loss_b = eb.square().mean() + 0.2 * ((eb.roll(-1, -1) - eb).square().mean() + (eb.roll(-1, -2) - eb).square().mean())
                loss = loss_b + ep_.square().mean() + 0.10 * cov + 0.01 * tv_penalty(u)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                losses.append(float(loss.detach().item()))
            sched.step()
            # Deterministic validation pass (same seed 5041 as run_flowgc_benchmark.py)
            model.eval()
            val_gen = torch.Generator(device=DEVICE).manual_seed(5041)
            vs = []
            with torch.no_grad():
                for ix in range(60):
                    xbi = val["background"][ix:ix+1].to(DEVICE)
                    ti = val["truth"][ix:ix+1].to(DEVICE)
                    ei = val["ensemble"][ix:ix+1, :8].to(DEVICE, dtype=torch.float32)
                    yi, mi = sample_observations(ti, obs_std, True, val_gen)
                    p, _ = enkf_update_chordal(xbi, ei, yi, mi, obs_std, "FlowGC", kernels, d1, u=model(xbi, ei))
                    vs.append(0.5 * (((p - ti) / std.view(1, 2, 1, 1)).square().mean((2, 3)).sum(1)).item())
            vscore = float(np.mean(vs))
            if vscore < best_val:
                best_val, best_ep = vscore, ep + 1
                torch.save({"model": model.state_dict(), "epoch": best_ep, "val_score": best_val}, CKPT_PATH)
            model.train()
            if (ep + 1) % 5 == 0 or ep == 0:
                print(f"[FlowGC chordal] ep={ep+1:02d}/45 train={np.mean(losses):.5f} val={vscore:.5f} best={best_val:.5f}@ep{best_ep}", flush=True)
        ck = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ck["model"])
    model.eval()

    # Step 4: Evaluate FlowGC (K=4,8,12,16) and GC-1999 CrossTuned (K=8,32,64) under S1xS1 chordal product.
    results = {}
    with torch.no_grad():
        for label, method, k in [
            ("FlowGC_Chordal_K4", "FlowGC", 4),
            ("FlowGC_Chordal_K8", "FlowGC", 8),
            ("FlowGC_Chordal_K12", "FlowGC", 12),
            ("FlowGC_Chordal_K16", "FlowGC", 16),
            ("GC_Chordal_K8", "GC", 8),
            ("GC_Chordal_K32", "GC", 32),
            ("GC_Chordal_K64", "GC", 64),
        ]:
            ens_k = ens_test[:, :k].to(DEVICE, dtype=torch.float32)
            out_pair = {}
            for scen, msk_all in (("both", masks_b), ("psi_only", masks_p)):
                preds, diags, times = [], [], []
                for i in range(20):
                    if method == "FlowGC":
                        def run_once():
                            u = model(xb[i:i+1], ens_k[i:i+1])
                            return enkf_update_chordal(xb[i:i+1], ens_k[i:i+1], y[i:i+1], msk_all[i:i+1], obs_std, "FlowGC", kernels, d1, u=u, return_diag=True)
                    else:
                        gp = gc_chordal[str(k)]
                        def run_once():
                            return enkf_update_chordal(xb[i:i+1], ens_k[i:i+1], y[i:i+1], msk_all[i:i+1], obs_std, "GC", kernels, d1, radius=gp["radius"], gamma=gp["gamma"], return_diag=True)
                    p, dg = run_once()
                    preds.append(p); diags.append(dg)
                    if scen == "both":
                        ev1, ev2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        ev1.record()
                        if method == "FlowGC":
                            u_t = model(xb[i:i+1], ens_k[i:i+1])
                            enkf_update_chordal(xb[i:i+1], ens_k[i:i+1], y[i:i+1], msk_all[i:i+1], obs_std, "FlowGC", kernels, d1, u=u_t)
                        else:
                            gp = gc_chordal[str(k)]
                            enkf_update_chordal(xb[i:i+1], ens_k[i:i+1], y[i:i+1], msk_all[i:i+1], obs_std, "GC", kernels, d1, radius=gp["radius"], gamma=gp["gamma"])
                        ev2.record(); torch.cuda.synchronize()
                        times.append(ev1.elapsed_time(ev2))
                res = normalized_rmse(torch.cat(preds), xt, std)
                out_pair[scen] = {
                    "combined_norm_rmse": res["combined_norm_rmse"],
                    "rmse_psi": res["rmse_psi"],
                    "rmse_q": res["rmse_q"],
                    "min_lambda_min": min(d["lambda_min"] for d in diags),
                    "min_schur_min": min(d["schur_min"] for d in diags),
                    "max_diag_error": max(d["diag_error"] for d in diags),
                    "da_ms": float(np.mean(times)) if times else None,
                }
                assert out_pair[scen]["min_lambda_min"] >= -1e-6
                assert out_pair[scen]["min_schur_min"] >= -1e-6
                assert out_pair[scen]["max_diag_error"] < 1e-6
            results[label] = out_pair
            print(f"[eval] {label:20s} Both={out_pair['both']['combined_norm_rmse']:.5f} "
                  f"psi={out_pair['both']['rmse_psi']:.5f} q={out_pair['both']['rmse_q']:.5f} "
                  f"psiOnly_q={out_pair['psi_only']['rmse_q']:.5f} "
                  f"minLam={out_pair['both']['min_lambda_min']:+.2e} "
                  f"da_ms={out_pair['both']['da_ms']:.2f}", flush=True)

    # Compute key comparisons vs wrapped Euclidean Table 1.
    f8 = results["FlowGC_Chordal_K8"]["both"]["combined_norm_rmse"]
    g8 = results["GC_Chordal_K8"]["both"]["combined_norm_rmse"]
    f12 = results["FlowGC_Chordal_K12"]["both"]["combined_norm_rmse"]
    g64 = results["GC_Chordal_K64"]["both"]["combined_norm_rmse"]
    deg_pct = 100.0 * (f8 - 0.13203) / 0.13203
    out = {
        "experiment": "B3: 2D Moist-QG Unconditionally PSD S1xS1 Chordal Product Kernel",
        "runtime_seconds": time.time() - t0,
        "params": model.parameter_count(),
        "best_epoch": best_ep,
        "best_val": best_val,
        "sanity_wrapped_k8_nrmse": s_res["combined_norm_rmse"],
        "fft_audit": fft_audit,
        "algebra_self_test_512": alg_test,
        "gc_chordal_tuning": gc_chordal,
        "results": results,
        "comparisons": {
            "FlowGC_K8_vs_GC_K8_both_red_pct": float(100.0 * (g8 - f8) / g8),
            "FlowGC_K8_vs_GC_K8_psiOnly_q_red_pct": float(100.0 * (results["GC_Chordal_K8"]["psi_only"]["rmse_q"] - results["FlowGC_Chordal_K8"]["psi_only"]["rmse_q"]) / results["GC_Chordal_K8"]["psi_only"]["rmse_q"]),
            "FlowGC_K12_beats_GC_K64_both": bool(f12 < g64),
            "FlowGC_K12_beats_GC_K64_psiOnly_q": bool(results["FlowGC_Chordal_K12"]["psi_only"]["rmse_q"] < results["GC_Chordal_K64"]["psi_only"]["rmse_q"]),
            "FlowGC_K8_change_vs_wrapped_table1_pct": float(deg_pct),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print("\n=== B3 SUMMARY ===", flush=True)
    print(json.dumps(out["comparisons"], indent=2), flush=True)
    print(f"Runtime: {out['runtime_seconds']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
