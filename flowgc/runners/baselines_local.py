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
import torch.nn as nn
import torch.nn.functional as F

from ..models.baselines import bishop_hodyss_update,sec_update,build_sec_table,DiffParamGC3D,PROJECTIONS,ml_psd_proj_update
from .data import SCENES,KS,GC,PLAIN,RAW,N,DIM,save,Network,anomalies,innovation,check,STATION_HASH,VARS,preload,stats3,dense_solve,gc_columns,covariance
from ..geometry import Globe
from ..models.flowgc_3d import FlowGCNetLoc3Dv2, ML, sample_sites
from ..features import dynamics,features_v2 as features
from ..solvers import eigenvalues,gc_factors,_SolveSPD
from ..io_utils import atomic_save_torch,code_hash,signature
KS_EVAL = (8, 15, 25)
BH_GRID = tuple(itertools.product((1, 2), (600, 1000, 1600, 2200, 3000), (0.35, 0.60, 1.00), (0.25, 0.50, 1.00)))
DIFF_EPOCHS = 50


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_experiment():
    d = torch.load(CACHE72, map_location="cpu", mmap=True, weights_only=True)
    assert d["lead_hours"] == 72 and d["igra"]["sha256"] == STATION_HASH == sha256(P2_DIR / "outputs" / "igra2-station-list.txt")
    check(d)
    preload(d,D)
    globe = Globe(*(d[k].to(D) for k in ("lat", "lon", "levels_hpa")))
    stats = {k: d[k].to(D) for k in ("mean", "std", "err_std")}
    stats.update(stats3(d["ens_train"],globe,D,dynamics,OUT/'dyn_stats.pt',signature(sha256(CACHE72),code_hash())))
    pool = d["igra_mask"].flatten().nonzero().flatten()
    assert len(pool) == 526
    sites = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(SEED))[:160]].sort().values
    nets = [Network(sites.to(D), s) for s in range(3)]
    active = globe.active_mask(nets[0].sites)
    return d, globe, stats, pool.to(D), nets, active


def make_case(d, split, i, net, scale):
    e = d["ens_" + split][i].to(D).float()
    ref = d["era5_" + split][i].to(D)
    g = torch.Generator(device=D).manual_seed((50000 if split == "val" else 80000) + i)
    noise = torch.randn(ref.shape, generator=g, device=D)
    obs = (ref + 0.3 * scale * noise).flatten()[net.idx]
    return e, ref, obs


def zonal_highk_ratio(pred_std: torch.Tensor, truth_std: torch.Tensor, k_min: int = 16) -> float:
    fp = torch.fft.rfft(pred_std, dim=-1)
    ft = torch.fft.rfft(truth_std, dim=-1)
    ep = fp[..., k_min:].abs().square().mean().item()
    et = ft[..., k_min:].abs().square().mean().item()
    return float(ep / max(et, 1e-12))


def eval_method(name, fn, d, globe, stats, net, active, *, k: int = 8, proto: str = "A",
                n_days=None, run_psd_audit=True, n_audit=182):
    """Strict separation: pure CUDA timing loop first, FP64 eigvalsh PSD audit loop second."""
    scale = stats["err_std"]
    mean, std = stats["mean"], stats["std"]
    area = globe.area[:, None]
    area_d = area.double()
    area_act_d = (area_d * active.double()) / (area_d * active.double()).mean()
    void = ~active
    area_void_d = (area_d * void.double()) / (area_d * void.double()).mean()
    n_test = len(d["era5_test"]) if n_days is None else min(n_days, len(d["era5_test"]))

    # Warmup
    for _ in range(3):
        e0, ref0, y0 = make_case(d, "test", 0, net, scale)
        fn(e0.mean(0), e0, y0, None)
    torch.cuda.synchronize()

    errs, times_ms, infos, diag_dists, hk_ratios = [], [], [], [], []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        for i in range(n_test):
            e, ref, y = make_case(d, "test", i, net, scale)
            xb = e.mean(0) if proto == "A" else e[:k].mean(0)
            ev0.record()
            pred, info, dd = fn(xb, e, y, None)
            ev1.record()
            ev1.synchronize()
            times_ms.append(ev0.elapsed_time(ev1))
            infos.append(int(info.item()) if info is not None else 0)
            if dd is not None:
                diag_dists.append(dd)
            sq = ((pred - ref) / scale).double().square()
            noda_sq = ((xb - ref) / scale).double().square()
            g_mse = (sq * area_d).mean().item()
            a_mse = (sq * area_act_d).mean().item()
            v_mse = (sq * area_void_d).mean().item()
            nv_mse = (noda_sq * area_void_d).mean().item()
            errs.append((g_mse, a_mse, v_mse, nv_mse))
            hk_ratios.append(zonal_highk_ratio((pred - mean) / std, (ref - mean) / std, k_min=16))

    diags = []
    if run_psd_audit:
        with torch.no_grad():
            for i in range(min(n_test, n_audit)):
                e, ref, y = make_case(d, "test", i, net, scale)
                ek = e[:k]
                xb = e.mean(0) if proto == "A" else ek.mean(0)
                rec = []
                fn(xb, e, y, rec)
                if rec:
                    physical = (ek - ek.mean(0)).view(k, DIM)[:, net.idx]
                    diags.append(eigenvalues(rec[0], physical))

    g_arr = np.array([x[0] for x in errs])
    a_arr = np.array([x[1] for x in errs])
    v_arr = np.array([x[2] for x in errs])
    nv_arr = np.array([x[3] for x in errs])
    void_nrmse = float(np.sqrt(v_arr.mean()))
    noda_void_nrmse = float(np.sqrt(nv_arr.mean()))
    out = dict(
        method=name,
        n_days=n_test,
        combined_norm_rmse=float(np.sqrt(g_arr.mean())),
        da_active_norm_rmse=float(np.sqrt(a_arr.mean())),
        ocean_void_nrmse=void_nrmse,
        ocean_void_drift_vs_noda=void_nrmse - noda_void_nrmse,
        highk_analysis_ratio_k16=float(np.mean(hk_ratios)),
        per_sample_ms=float(np.mean(times_ms)),
        cholesky_fail_pct=float(100.0 * sum(1 for c in infos if c > 0) / max(1, len(infos))),
        max_diag_distortion=float(max(diag_dists)) if diag_dists else 0.0,
    )
    if diags:
        out["lambda_min_min"] = float(min(x["lambda_min"] for x in diags))
        out["schur_min_min"] = float(min(x["schur_min"] for x in diags))
        out["psd_violation_pct"] = float(100.0 * sum(1 for x in diags if min(x["lambda_min"], x["schur_min"]) < -1e-6) / len(diags))
        out["diag_error_max"] = float(max(x["diag_error"] for x in diags))
    return out


def run_bishop_hodyss(d, globe, stats, nets, active, smoke=False):
    scale, area = stats["err_std"], globe.area[:, None]
    net0 = nets[0]
    grid = BH_GRID[:2] if smoke else BH_GRID
    val_days = 4 if smoke else len(d["era5_val"])
    test_days = 4 if smoke else len(d["era5_test"])
    results = {"val_best": {}, "A": {}, "B": {}}

    for k in (KS_EVAL[:1] if smoke else KS_EVAL):
        # Load validation pool
        pool = []
        for i in range(val_days):
            ens, ref, y = make_case(d, "val", i, net0, scale)
            e = ens[:k]
            pool.append((anomalies(e, scale), ens.mean(0), e.mean(0), ref, y))
        best_score, best_params = 1e9, None
        for params in grid:
            p, h, v, gamma = params
            factors = gc_factors(globe, net0.ch, net0.sites, (h, v, gamma))
            sc = []
            with torch.no_grad():
                for a, xba, xbb, ref, y in pool:
                    rhs = torch.stack([innovation(x, y, net0, scale) for x in (xba, xbb)], dim=1)
                    delta, _ = bishop_hodyss_update(globe, a, net0, rhs, params, factors=factors)
                    for idx_b, xb in enumerate((xba, xbb)):
                        pred = xb + delta[:, idx_b].view_as(xb) * scale
                        sc.append((((pred - ref) / scale).square() * area).mean().item())
            va = math.sqrt(np.mean(sc[0::2]))
            vb = math.sqrt(np.mean(sc[1::2]))
            score = 0.5 * (va + vb)
            if score < best_score:
                best_score, best_params = score, list(params)
        results["val_best"][str(k)] = {"params": best_params, "val_score": best_score}
        print(f"[BH] K={k} best={best_params} val={best_score:.5f}", flush=True)

        p, h, v, gamma = best_params
        for s_idx, s_name in enumerate(SCENES):
            net = nets[s_idx]
            factors = gc_factors(globe, net.ch, net.sites, (h, v, gamma))
            for proto in ("A", "B"):
                def _fn(xb, e, y, rec, _net=net, _k=k, _p=best_params, _fac=factors, _proto=proto):
                    ek = e[:_k]
                    xbu = e.mean(0) if _proto == "A" else ek.mean(0)
                    a = anomalies(ek, scale)
                    rhs = innovation(xbu, y, _net, scale)
                    delta, info = bishop_hodyss_update(globe, a, _net, rhs, _p, factors=_fac, record=rec)
                    return xbu + delta.view_as(xbu) * scale, info, None
                res = eval_method(f"BH_K{k}", _fn, d, globe, stats, net, active, k=k, proto=proto,
                                  n_days=test_days, run_psd_audit=(s_idx == 0 and proto == "A"))
                results[proto].setdefault(s_name, {})[f"K{k}"] = res
                print(f"[BH] {proto} {s_name} K={k}: g={res['combined_norm_rmse']:.4f} a={res['da_active_norm_rmse']:.4f} ms={res['per_sample_ms']:.2f}", flush=True)
    return results


def run_anderson_sec(d, globe, stats, nets, active, smoke=False):
    scale = stats["err_std"]
    # Reuse sealed GC-3D CrossTuned best params from Phase 2A-v2 JSON (fair comparison)
    p2a = json.loads((P2_DIR / "outputs" / "phase2a_v2_metrics.json").read_text(encoding="utf-8"))
    gc_best = p2a["gc_validation"]
    test_days = 4 if smoke else len(d["era5_test"])
    results = {"gc_params_used": {}, "A": {}, "B": {}}
    n_mc = 4000 if smoke else 40000

    for k in (KS_EVAL[:1] if smoke else KS_EVAL):
        lut_np = build_sec_table(k, n_mc=n_mc)
        lut = torch.tensor(lut_np, device=D)
        # Extract GC CrossTuned params for K
        gp = gc_best[str(k)]["GC_3D_Separable_CrossTuned"]
        results["gc_params_used"][str(k)] = list(gp)
        for s_idx, s_name in enumerate(SCENES):
            net = nets[s_idx]
            factors = gc_factors(globe, net.ch, net.sites, tuple(gp))
            for proto in ("A", "B"):
                def _fn(xb, e, y, rec, _net=net, _k=k, _gp=tuple(gp), _lut=lut, _fac=factors, _proto=proto):
                    ek = e[:_k]
                    xbu = e.mean(0) if _proto == "A" else ek.mean(0)
                    a = anomalies(ek, scale)
                    rhs = innovation(xbu, y, _net, scale)
                    delta, info = sec_update(globe, a, _net, rhs, _gp, _lut, factors=_fac, record=rec)
                    return xbu + delta.view_as(xbu) * scale, info, None
                res = eval_method(f"SEC_K{k}", _fn, d, globe, stats, net, active, k=k, proto=proto,
                                  n_days=test_days, run_psd_audit=(s_idx == 0 and proto == "A"))
                results[proto].setdefault(s_name, {})[f"K{k}"] = res
                print(f"[SEC] {proto} {s_name} K={k}: g={res['combined_norm_rmse']:.4f} a={res['da_active_norm_rmse']:.4f} chol_fail={res['cholesky_fail_pct']:.1f}% ms={res['per_sample_ms']:.2f}", flush=True)
    return results


def run_ml_psd_proj(d, globe, stats, nets, active, smoke=False):
    scale = stats["err_std"]
    ckpt_path = P2_DIR / "outputs" / "72h_v2_Unconstrained_ML_3D.pt"
    ckpt = torch.load(ckpt_path, map_location=D, weights_only=True)
    model = FlowGCNetLoc3Dv2(ML).to(D)
    model.load_state_dict(ckpt["model"])
    model.eval()
    test_days = 4 if smoke else len(d["era5_test"])
    results = {"A": {}, "B": {}}
    for tag, mode in PROJECTIONS.items():
        for s_idx, s_name in enumerate(SCENES):
            net = nets[s_idx]
            for proto in ("A", "B"):
                def _fn(xb, e, y, rec, _net=net, _mode=mode, _proto=proto):
                    ek = e[:8]
                    xbu = e.mean(0) if _proto == "A" else ek.mean(0)
                    u = model.embed(features(xbu[None], ek[None], globe, stats))
                    a = anomalies(ek, scale)
                    rhs = innovation(xbu, y, _net, scale)
                    delta, info, dd = ml_psd_proj_update(globe, u, a, _net, rhs, mode=_mode, record=rec)
                    return xbu + delta.view_as(xbu) * scale, info, dd
                res = eval_method(tag, _fn, d, globe, stats, net, active, k=8, proto=proto,
                                  n_days=test_days, run_psd_audit=(s_idx == 0))
                res["projection"] = mode
                res["audit_scope"] = "obs localization and Schur product" if s_idx == 0 else None
                if mode == "shift":
                    assert res["max_diag_distortion"] == 0.
                results[proto].setdefault(s_name, {})[tag] = res
                print(f"[{tag}] {proto} {s_name}: g={res['combined_norm_rmse']:.4f} a={res['da_active_norm_rmse']:.4f} chol_fail={res['cholesky_fail_pct']:.1f}% dd={res['max_diag_distortion']:.4f} ms={res['per_sample_ms']:.2f}", flush=True)
    return results


def run_diff_param_gc(d, globe, stats, pool, nets, active, smoke=False):
    scale, area = stats["err_std"], globe.area[:, None]
    torch.manual_seed(SEED)
    model = DiffParamGC3D().to(D)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
    epochs = 2 if smoke else DIFF_EPOCHS
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val, best_state = 1e9, None
    ckpt_path = OUT / "diff_param_gc_3d.pt"
    n_train = 16 if smoke else len(d["ens_train"])
    n_val = 4 if smoke else len(d["era5_val"])
    history = []

    for epoch in range(epochs):
        t0 = time.perf_counter()
        g = torch.Generator(device=D).manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        losses = []
        perm = rng.permutation(len(d["ens_train"]))[:n_train]
        for step, i in enumerate(perm):
            m = int(rng.integers(120, 181))
            sites = sample_sites(pool, globe.area, m, rng.random() < 0.5, g)
            net = Network(sites, int(rng.choice(3, p=[0.5, 0.25, 0.25])))
            k = int(rng.choice((5, 8, 10, 15), p=[0.20, 0.45, 0.20, 0.15]))
            ens = d["ens_train"][i].to(D).float()
            truth = d["era5_train"][i].to(D)
            ek = ens[torch.randperm(24, device=D, generator=g)[:k]]
            xb = ens.mean(0) if rng.random() < 0.5 else ek.mean(0)
            a = anomalies(ek, scale)
            target = ((truth - xb) / scale).flatten()
            obs = target[net.idx] + 0.3 * torch.randn(len(net.idx), device=D, generator=g)
            noise = 0.3 * torch.randn(k, len(net.idx), device=D, generator=g)
            noise -= noise.mean(0, keepdim=True)
            rhs = (obs + noise - a[:, net.idx]).T
            delta, _ = model.update(globe, a, net, rhs)
            xa = a + delta.T
            mean = xa.mean(0)
            post = ((mean - target).reshape(15, 32, 64).square() * area).mean()
            spread = ((xa - mean).reshape(k, 15, 32, 64).square() * area).mean().sqrt()
            rmse = post.sqrt()
            spread_loss = 0.15 * F.relu(0.85 * rmse - spread).square() + 0.03 * (spread - rmse).square()
            idx = torch.randperm(DIM, device=D, generator=g)[:256]
            small, full = a[:, idx], anomalies(ens, scale)[:, idx]
            gram = model.pair(globe, idx, idx)
            cov = (gram * (small.T @ small / (k - 1)) - full.T @ full / 23).square().mean()
            loss = post + 0.15 * cov + 0.05 * spread_loss
            (loss / min(8, len(perm) - step // 8 * 8)).backward()
            losses.append(loss.detach().item())
            if (step + 1) % 8 == 0 or step == len(perm) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()
        model.eval()
        sc = []
        with torch.no_grad():
            for i in range(n_val):
                ens, ref, y = make_case(d, "val", i, nets[0], scale)
                ek = ens[:8]
                a = anomalies(ek, scale)
                for xb in (ens.mean(0), ek.mean(0)):
                    delta, _ = model.update(globe, a, nets[0], innovation(xb, y, nets[0], scale))
                    pred = xb + delta.view_as(xb) * scale
                    sc.append((((pred - ref) / scale).square() * area).mean().item())
        va, vb = math.sqrt(np.mean(sc[0::2])), math.sqrt(np.mean(sc[1::2]))
        val = 0.5 * (va + vb)
        if val < best_val:
            best_val = val
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
            if not smoke:
                atomic_save_torch({"model": best_state, "val": best_val, "epoch": epoch + 1}, ckpt_path)
        history.append({"epoch": epoch + 1, "train": float(np.mean(losses)), "val": val, "A": va, "B": vb,
                        "sec": time.perf_counter() - t0})
        print(f"[DiffParamGC] ep={epoch+1}/{epochs} train={history[-1]['train']:.4f} val={val:.4f} sec={history[-1]['sec']:.1f}", flush=True)

    model.load_state_dict({kk: vv.to(D) for kk, vv in best_state.items()})
    model.eval()
    lh, lv = model.radii()
    learned = {
        "lh_km": lh.detach().cpu().tolist(),
        "lv_logp": lv.detach().cpu().tolist(),
        "cross_corr": model.cross_corr().detach().cpu().tolist(),
        "scale_weights": model.scale_weights().detach().cpu().tolist(),
        "params": sum(p.numel() for p in model.parameters()),
    }
    test_days = 4 if smoke else len(d["era5_test"])
    results = {"learned": learned, "history": history, "A": {}, "B": {}}
    for k in (KS_EVAL[:1] if smoke else KS_EVAL):
        for s_idx, s_name in enumerate(SCENES):
            net = nets[s_idx]
            for proto in ("A", "B"):
                def _fn(xb, e, y, rec, _net=net, _k=k, _proto=proto):
                    ek = e[:_k]
                    xbu = e.mean(0) if _proto == "A" else ek.mean(0)
                    a = anomalies(ek, scale)
                    rhs = innovation(xbu, y, _net, scale)
                    delta, info = model.update(globe, a, _net, rhs, record=rec)
                    return xbu + delta.view_as(xbu) * scale, info, None
                res = eval_method(f"DiffParamGC_K{k}", _fn, d, globe, stats, net, active, k=k, proto=proto,
                                  n_days=test_days, run_psd_audit=(s_idx == 0 and proto == "A"))
                results[proto].setdefault(s_name, {})[f"K{k}"] = res
                print(f"[DiffParamGC] {proto} {s_name} K={k}: g={res['combined_norm_rmse']:.4f} a={res['da_active_norm_rmse']:.4f} ms={res['per_sample_ms']:.2f}", flush=True)
    return results



def run(args):
    global P2_DIR,CACHE72,OUT,SEED,D
    P2_DIR=args.data/'phase2_real_atm'
    CACHE72=P2_DIR/'outputs'/'wb2_ifs_ens_64x32_72h.pt'
    OUT,SEED,D=args.out,args.seed,args.device

    out_path = OUT / ("local_3d_baselines_smoke.json" if args.smoke else "local_3d_baselines_metrics.json")
    all_res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() and not args.smoke else {}
    d, globe, stats, pool, nets, active = load_experiment()

    if "bh" in args.only:
        all_res["BishopHodyss_PowerLaw"] = run_bishop_hodyss(d, globe, stats, nets, active, smoke=args.smoke)
        save(all_res, out_path)
    if "sec" in args.only:
        all_res["Anderson_SEC_2012"] = run_anderson_sec(d, globe, stats, nets, active, smoke=args.smoke)
        save(all_res, out_path)
    if "proj" in args.only:
        all_res["Unconstrained_ML_PSD_Proj"] = run_ml_psd_proj(d, globe, stats, nets, active, smoke=args.smoke)
        save(all_res, out_path)
    if "diffgc" in args.only:
        all_res["DiffParamGC_3D"] = run_diff_param_gc(d, globe, stats, pool, nets, active, smoke=args.smoke)
        save(all_res, out_path)
    print(f"DONE. Saved -> {out_path}", flush=True)
