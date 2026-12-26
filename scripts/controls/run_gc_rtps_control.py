"""Experiment B1: Matched GC-1999 CT + RTPS (K=8) control & 10-trajectory 2D cycling.

Strictly read-only imports from diagnostics/, verification/, verification_cycling/, baselines_modern/.
Writes ONLY to <out>/b1_gc_rtps_metrics.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

import argparse

parser = argparse.ArgumentParser(description="Matched GC-1999 CT + RTPS (K=8) & 10-trajectory 2D Moist-QG cycling.")
parser.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing sealed 2D Moist-QG directories.")
parser.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/revision_controls/outputs).")
_ARGS, _ = parser.parse_known_args()
ROOT = _ARGS.root.resolve()
OUT = (_ARGS.out if _ARGS.out is not None else ROOT / "revision_controls" / "outputs").resolve()
OUT_JSON = OUT / "b1_gc_rtps_metrics.json"

sys.path[:0] = [
    str(ROOT / "diagnostics"),
    str(ROOT / "verification"),
    str(ROOT / "verification_cycling"),
    str(ROOT / "baselines_modern"),
]
from moist_qg_pde import MoistQGSolver  # noqa: E402
from flowgc_v2 import FlowGCNetLocV2  # noqa: E402
from run_cycling_and_ood import D, gp, init_ens, metric, summary, update  # noqa: E402
from run_2d_rtps import apply_rtps  # noqa: E402

ALPHA_INF_GRID = (1.00, 1.03, 1.06, 1.10, 1.15, 1.20)
ALPHA_RTPS_GRID = (0.00, 0.25, 0.40, 0.55, 0.70, 0.85)


@torch.no_grad()
def run_cycles_generic(
    solver: MoistQGSolver,
    xs: torch.Tensor,
    obsstd: torch.Tensor,
    std: torch.Tensor,
    method: str,
    model: FlowGCNetLocV2 | None,
    rad: float,
    gam: float,
    alpha_inf: float,
    alpha_rtps: float,
    psi: bool = False,
    k: int = 8,
    save_starts: bool = False,
    label: str = "run",
):
    records = []
    starts = {}
    for ti in range(len(xs)):
        ens64, truth = init_ens(solver, xs[ti].to(D), 64, 7000 + ti, True)
        state = ens64[:k].clone()
        gen = torch.Generator(device=D).manual_seed(9000 + ti * 100)
        per = []
        alive = True
        for t in range(30):
            msk = (torch.rand((64, 64), device=D, generator=gen) < 0.03).repeat(2, 1, 1)
            if psi:
                msk[1].zero_()
            y = truth + torch.randn((2, 64, 64), device=D, generator=gen) * obsstd[:, None, None]
            r = {
                "cycle": t + 1,
                "diverged": not alive,
                "neg_q_pct": 0.0,
                "jitter": None,
                "lambda_min": None,
                "forecast_combined_norm_rmse": None,
                "spread_skill_ratio": None,
                "analysis_combined_norm_rmse": None,
                "analysis_rmse_psi": None,
                "analysis_rmse_q": None,
                "analysis_norm_rmse_psi": None,
                "analysis_norm_rmse_q": None,
            }
            a = None
            if alive and torch.isfinite(state).all():
                fm = metric(state.mean(0, keepdim=True), truth[None], std)
                spread = (state - state.mean(0, keepdim=True)).square().mean((0, 2, 3)).sqrt() / std
                r["forecast_combined_norm_rmse"] = fm["combined_norm_rmse"]
                r["spread_skill_ratio"] = float(
                    spread.mean()
                    / torch.tensor([fm["norm_rmse_psi"], fm["norm_rmse_q"]], device=D).mean().clamp_min(1e-12)
                )
                rg = torch.Generator(device=D).manual_seed(800000 + ti * 1000 + t * 10 + k)
                try:
                    a, dg = update(state, y, msk, obsstd, method, alpha_inf, model, None, rad, gam, rg)
                    r["jitter"] = dg["jitter"]
                    r["lambda_min"] = dg["lambda_min"]
                    if not torch.isfinite(a).all():
                        raise RuntimeError("nonfinite analysis before RTPS")
                    a = apply_rtps(state, a, alpha_rtps)
                    if not torch.isfinite(a).all():
                        raise RuntimeError("nonfinite analysis after RTPS")
                    r["neg_q_pct"] = float((a[:, 1] < 0).float().mean() * 100.0)
                    a[:, 1].clamp_(min=0.0)
                except (RuntimeError, ValueError) as ex:
                    alive = False
                    r["diverged"] = True
                    r["error"] = str(ex)
                    a = None
                if a is not None:
                    am = metric(a.mean(0, keepdim=True), truth[None], std)
                    r.update(
                        {
                            "analysis_combined_norm_rmse": am["combined_norm_rmse"],
                            "analysis_rmse_psi": am["rmse_psi"],
                            "analysis_rmse_q": am["rmse_q"],
                            "analysis_norm_rmse_psi": am["norm_rmse_psi"],
                            "analysis_norm_rmse_q": am["norm_rmse_q"],
                        }
                    )
                    if not math.isfinite(am["combined_norm_rmse"]) or am["combined_norm_rmse"] > 5.0:
                        alive = False
                        r["diverged"] = True
            else:
                alive = False
                r["diverged"] = True
            per.append(r)
            if save_starts and not psi and (t + 1) in (10, 15, 20, 25, 30):
                starts[(ti, t + 1)] = None if a is None else a.mean(0).clone()

            if a is not None:
                z_in = torch.cat((solver.psi_to_zeta(a[:, 0]), solver.psi_to_zeta(truth[None, 0])), 0)
                q_in = torch.cat((a[:, 1].clamp_min(0.0), truth[None, 1].clamp_min(0.0)), 0)
                zn, qn = solver.integrate(z_in, q_in, 80)
                nxt = torch.stack((solver.zeta_to_psi(zn[:-1]), qn[:-1]), 1)
                truth = torch.stack((solver.zeta_to_psi(zn[-1:])[0], qn[-1:][0]))
                if not torch.isfinite(nxt).all():
                    alive = False
                    r["diverged"] = True
                    r["error"] = "nonfinite after 80-step forecast"
                else:
                    state = nxt
            else:
                zt, qt = solver.integrate(solver.psi_to_zeta(truth[None, 0]), truth[None, 1].clamp_min(0.0), 80)
                truth = torch.stack((solver.zeta_to_psi(zt)[0], qt[0]))
        records.append(per)
    return {label: records}, starts


@torch.no_grad()
def tune_grid(
    solver: MoistQGSolver,
    xval0: torch.Tensor,
    obsstd: torch.Tensor,
    std: torch.Tensor,
    method: str,
    model: FlowGCNetLocV2 | None,
    rad: float,
    gam: float,
    inf_grid=ALPHA_INF_GRID,
    rtps_grid=ALPHA_RTPS_GRID,
    k: int = 8,
):
    grid = []
    for alpha_inf in inf_grid:
        for alpha_rtps in rtps_grid:
            ens, truth = init_ens(solver, xval0.to(D), k, 30000 + k, True)
            gen = torch.Generator(device=D).manual_seed(32000 + k)
            nrmse_vals, ssr_vals = [], []
            diverged = False
            err = None
            for t in range(15):
                if not torch.isfinite(ens).all() or not torch.isfinite(truth).all():
                    diverged = True
                    err = "nonfinite state before update"
                    break
                mask = (torch.rand((64, 64), device=D, generator=gen) < 0.03).repeat(2, 1, 1)
                y = truth + torch.randn((2, 64, 64), device=D, generator=gen) * obsstd[:, None, None]
                fm = metric(ens.mean(0, keepdim=True), truth[None], std)
                spread = (ens - ens.mean(0, keepdim=True)).square().mean((0, 2, 3)).sqrt() / std
                ssr = float(
                    spread.mean()
                    / torch.tensor([fm["norm_rmse_psi"], fm["norm_rmse_q"]], device=D).mean().clamp_min(1e-12)
                )
                try:
                    post, _ = update(ens, y, mask, obsstd, method, alpha_inf, model, None, rad, gam, gen)
                    if not torch.isfinite(post).all():
                        raise RuntimeError("nonfinite analysis")
                    post = apply_rtps(ens, post, alpha_rtps)
                    post[:, 1].clamp_(min=0.0)
                    if not torch.isfinite(post).all():
                        raise RuntimeError("nonfinite after RTPS")
                except RuntimeError as ex:
                    diverged = True
                    err = str(ex)
                    break
                if t >= 5:
                    nrmse_vals.append(metric(post.mean(0, keepdim=True), truth[None], std)["combined_norm_rmse"])
                    ssr_vals.append(ssr)
                z_in = torch.cat((solver.psi_to_zeta(post[:, 0]), solver.psi_to_zeta(truth[None, 0])), 0)
                q_in = torch.cat((post[:, 1].clamp_min(0.0), truth[None, 1].clamp_min(0.0)), 0)
                zn, qn = solver.integrate(z_in, q_in, 80)
                ens = torch.stack((solver.zeta_to_psi(zn[:-1]), qn[:-1]), 1)
                truth = torch.stack((solver.zeta_to_psi(zn[-1:])[0], qn[-1:][0]))
                if not torch.isfinite(ens).all() or not torch.isfinite(truth).all():
                    diverged = True
                    err = "nonfinite after 80-step forecast"
                    break
            row = {
                "alpha_inf": alpha_inf,
                "alpha_rtps": alpha_rtps,
                "val_steady_nrmse": float(np.mean(nrmse_vals)) if (not diverged and nrmse_vals) else None,
                "val_steady_ssr": float(np.mean(ssr_vals)) if (not diverged and ssr_vals) else None,
                "diverged": diverged,
                "error": err,
            }
            grid.append(row)
            print(
                f"[tune {method}] inf={alpha_inf:.2f} rtps={alpha_rtps:.2f} "
                f"nrmse={row['val_steady_nrmse']} ssr={row['val_steady_ssr']} div={diverged}",
                flush=True,
            )
    return grid


def select_best(grid):
    valid = [r for r in grid if not r["diverged"] and r["val_steady_nrmse"] is not None]
    unconstrained_best = min(valid, key=lambda r: r["val_steady_nrmse"])
    ssr_constrained = [r for r in valid if 0.70 <= r["val_steady_ssr"] <= 1.15]
    chosen = min(ssr_constrained, key=lambda r: r["val_steady_nrmse"]) if ssr_constrained else unconstrained_best
    return {
        "chosen": chosen,
        "ssr_constraint_satisfied": bool(ssr_constrained),
        "unconstrained_best": unconstrained_best,
        "grid": grid,
    }


@torch.no_grad()
def run_downstream_forecast(solver, records_biv, label, starts, xs, mean, std):
    n_traj = len(xs)
    xt = xs.to(D)
    z, q = solver.integrate(solver.psi_to_zeta(xt[:, 0]), xt[:, 1].clamp_min(0.0), 80)
    truth = [torch.stack((solver.zeta_to_psi(z), q), 1)]
    for _ in range(34):
        z, q = solver.integrate(solver.psi_to_zeta(truth[-1][:, 0]), truth[-1][:, 1].clamp_min(0.0), 80)
        truth.append(torch.stack((solver.zeta_to_psi(z), q), 1))

    init_list = []
    for ti in range(n_traj):
        for cid in (10, 15, 20, 25, 30):
            initial = starts.get((ti, cid))
            if initial is None:
                continue
            ref = truth[cid - 1][ti : ti + 1]
            rec = records_biv[label][ti][cid - 1]
            e0 = abs(metric(initial[None], ref, std)["combined_norm_rmse"] - rec["analysis_combined_norm_rmse"])
            assert e0 < 1e-5, f"forecast init mismatch traj={ti} cyc={cid} err={e0}"
            init_list.append((ti, cid, initial))

    rows = {str(l): [] for l in range(1, 5)}
    per_traj_4 = {ti: [] for ti in range(n_traj)}
    if init_list:
        state = torch.stack([x[2] for x in init_list])
        z = solver.psi_to_zeta(state[:, 0])
        q = state[:, 1].clamp_min(0.0)
        for lead in range(1, 5):
            z, q = solver.integrate(z, q, 80)
            pred = torch.stack((solver.zeta_to_psi(z), q), 1)
            for j, (ti, cid, _) in enumerate(init_list):
                target = truth[cid - 1 + lead][ti : ti + 1]
                m = metric(pred[j : j + 1], target, std)
                acc = []
                for c in range(2):
                    a = (pred[j] - mean[0])[c].flatten()
                    b = (target[0] - mean[0])[c].flatten()
                    acc.append(float(a @ b / (a.norm() * b.norm()).clamp_min(1e-12)))
                item = {**m, "acc_psi": acc[0], "acc_q": acc[1], "acc_combined": sum(acc) / 2.0}
                rows[str(lead)].append(item)
                if lead == 4:
                    per_traj_4[ti].append(item["combined_norm_rmse"])
    return {
        **{
            str(l): ({k: float(np.mean([r[k] for r in rows[str(l)]])) for k in rows[str(l)][0]} if rows[str(l)] else None)
            for l in range(1, 5)
        },
        "valid_start_samples": len(init_list),
        "per_traj_4dt_nrmse": [float(np.mean(per_traj_4[ti])) if per_traj_4[ti] else None for ti in range(n_traj)],
    }


def per_traj_steady(records, key="analysis_combined_norm_rmse"):
    vals = []
    for tra in records:
        xs = [r[key] for r in tra if 11 <= r["cycle"] <= 30 and r.get(key) is not None and not r["diverged"]]
        vals.append(float(np.mean(xs)) if len(xs) == 20 else None)
    return vals


def paired_traj_stats(cand_list, ref_list, seed=2026):
    pairs = [(a, b) for a, b in zip(cand_list, ref_list) if a is not None and b is not None]
    a = np.array([p[0] for p in pairs], dtype=np.float64)
    b = np.array([p[1] for p in pairs], dtype=np.float64)
    diff = b - a  # positive => cand better
    rng = np.random.default_rng(seed)
    boot = rng.choice(diff, (10000, len(diff))).mean(axis=1)
    return {
        "n_traj": len(pairs),
        "cand_mean": float(a.mean()),
        "cand_std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "ref_mean": float(b.mean()),
        "ref_std": float(b.std(ddof=1)) if len(b) > 1 else 0.0,
        "mean_diff_ref_minus_cand": float(diff.mean()),
        "rel_pct": float(100.0 * (1.0 - a.mean() / b.mean())),
        "wins": int((diff > 0).sum()),
        "wilcoxon_p": float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(diff != 0) else 1.0,
        "bootstrap_ci95_diff": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "per_traj_cand": cand_list,
        "per_traj_ref": ref_list,
    }


def eval_full(solver, data, obsstd, std, method, model, rad, gam, alpha_inf, alpha_rtps, n_biv, n_psi, label):
    rec_biv, starts = run_cycles_generic(
        solver, data["x_true_test"][:n_biv], obsstd, std, method, model, rad, gam,
        alpha_inf, alpha_rtps, psi=False, k=8, save_starts=True, label=label,
    )
    rec_psi, _ = run_cycles_generic(
        solver, data["x_true_test"][:n_psi], obsstd, std, method, model, rad, gam,
        alpha_inf, alpha_rtps, psi=True, k=8, save_starts=False, label=label,
    )
    fc = run_downstream_forecast(solver, rec_biv, label, starts, data["x_true_test"][:n_biv], data["mean"].to(D), std)
    sm_biv = summary(rec_biv)[label]
    sm_psi = summary(rec_psi)[label]
    return {
        "alpha_inf": alpha_inf,
        "alpha_rtps": alpha_rtps,
        "bivariate_steady_t11_30": sm_biv,
        "psi_only_steady_t11_30": sm_psi,
        "downstream_forecast": fc,
        "per_traj_biv_nrmse": per_traj_steady(rec_biv[label], "analysis_combined_norm_rmse"),
        "per_traj_biv_ssr": per_traj_steady(rec_biv[label], "spread_skill_ratio"),
        "per_traj_psi_q": per_traj_steady(rec_psi[label], "analysis_rmse_q"),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("Interpreter=" + sys.executable, torch.cuda.get_device_name(), flush=True)

    sealed = json.loads((ROOT / "verification_cycling" / "outputs" / "cycling_ood_metrics_v2.json").read_text(encoding="utf-8"))
    gc_tune = json.loads((ROOT / "verification" / "outputs" / "gc_validation_tuning.json").read_text(encoding="utf-8"))
    sealed_fg_rtps = json.loads((ROOT / "baselines_modern" / "outputs" / "cycling_rtps_metrics.json").read_text(encoding="utf-8"))

    rad, gam = gp(gc_tune, 8)
    gc_sealed_alpha = sealed["alpha_inf_tuning_validation_only"]["GC_1999_CrossTuned_K8"]["alpha_inf"]
    fg_sealed_alpha = sealed["alpha_inf_tuning_validation_only"]["FlowGC_NetLoc_K8"]["alpha_inf"]
    sealed_gc_k8 = sealed["bivariate_30_cycle"]["steady_t11_30"]["GC_1999_CrossTuned_K8"]

    data = torch.load(ROOT / "diagnostics" / "outputs" / "moist_qg_data.pt", map_location="cpu", weights_only=True)
    std = data["std"].view(2).to(D)
    obsstd = 0.15 * data["dx_std"].view(2).to(D)
    model = FlowGCNetLocV2().to(D).eval()
    ckpt = torch.load(ROOT / "verification_cycling" / "outputs" / "FlowGC_NetLoc_v2.pt", map_location=D, weights_only=True)
    model.load_state_dict(ckpt["model"])
    solver = MoistQGSolver(device="cuda")

    # Sanity check: GC-1999 CT (K=8) with alpha_rtps=0.0 matches sealed Table 2 exactly.
    rec0, _ = run_cycles_generic(
        solver, data["x_true_test"][:5], obsstd, std, "GC", None, rad, gam,
        gc_sealed_alpha, 0.0, psi=False, k=8, label="GC_sanity",
    )
    s0 = summary(rec0)["GC_sanity"]
    nrmse_diff = abs(s0["analysis_combined_norm_rmse_mean"] - sealed_gc_k8["analysis_combined_norm_rmse_mean"])
    ssr_diff = abs(s0["spread_skill_ratio_mean"] - sealed_gc_k8["spread_skill_ratio_mean"])
    print(
        f"[sanity GC] rad={rad} gam={gam} alpha={gc_sealed_alpha:.2f}: "
        f"nrmse={s0['analysis_combined_norm_rmse_mean']:.6f} (diff={nrmse_diff:.2e}), "
        f"ssr={s0['spread_skill_ratio_mean']:.6f} (diff={ssr_diff:.2e})",
        flush=True,
    )
    assert nrmse_diff < 1e-4 and ssr_diff < 1e-4, f"GC sanity mismatch: {nrmse_diff}, {ssr_diff}"

    # Part A: Validation-only 6x6 grid search for GC-1999 CT + RTPS (K=8)
    gc_grid = tune_grid(solver, data["x_true_val"][0], obsstd, std, "GC", None, rad, gam)
    gc_tuning = select_best(gc_grid)
    print(f"[GC RTPS chosen] {gc_tuning['chosen']} (ssr_ok={gc_tuning['ssr_constraint_satisfied']})", flush=True)
    print(f"[GC RTPS uncon ] {gc_tuning['unconstrained_best']}", flush=True)

    # Extend sealed FlowGC v2 + RTPS grid with alpha_inf=1.20 so both search the exact same 6x6 grid.
    fg_grid_prev = list(sealed_fg_rtps["tuning_validation_only"]["grid"])
    fg_grid_ext = tune_grid(solver, data["x_true_val"][0], obsstd, std, "FlowGC", model, 8.0, 1.0,
                            inf_grid=(1.20,), rtps_grid=ALPHA_RTPS_GRID)
    fg_tuning = select_best(fg_grid_prev + fg_grid_ext)
    print(f"[FG RTPS 6x6 chosen] {fg_tuning['chosen']} (ssr_ok={fg_tuning['ssr_constraint_satisfied']})", flush=True)
    print(f"[FG RTPS 6x6 uncon ] {fg_tuning['unconstrained_best']}", flush=True)

    # Part B: Exact Table 2 test evaluation (5 biv / 3 psi / 25 forecast starts)
    gc_ch = gc_tuning["chosen"]
    gc_rtps_5 = eval_full(solver, data, obsstd, std, "GC", None, rad, gam,
                          gc_ch["alpha_inf"], gc_ch["alpha_rtps"], 5, 3, "GC_RTPS_K8")
    gc_uc = gc_tuning["unconstrained_best"]
    gc_uncon_5 = None
    if (gc_uc["alpha_inf"], gc_uc["alpha_rtps"]) != (gc_ch["alpha_inf"], gc_ch["alpha_rtps"]):
        gc_uncon_5 = eval_full(solver, data, obsstd, std, "GC", None, rad, gam,
                               gc_uc["alpha_inf"], gc_uc["alpha_rtps"], 5, 3, "GC_RTPS_uncon_K8")

    fg_ch = fg_tuning["chosen"]
    fg_rtps_5_6x6 = None
    if (fg_ch["alpha_inf"], fg_ch["alpha_rtps"]) != (
        sealed_fg_rtps["chosen_test"]["alpha_inf"], sealed_fg_rtps["chosen_test"]["alpha_rtps"]
    ):
        fg_rtps_5_6x6 = eval_full(solver, data, obsstd, std, "FlowGC", model, 8.0, 1.0,
                                  fg_ch["alpha_inf"], fg_ch["alpha_rtps"], 5, 3, "FlowGC_RTPS_6x6_K8")

    # Part C: Expanded 10-trajectory robustness check (10 biv / 10 psi / 50 forecast starts)
    # Use the 6x6 validation-chosen (alpha_inf, alpha_rtps) for both RTPS variants, plus sealed no-RTPS alphas.
    fg_orig_inf = sealed_fg_rtps["chosen_test"]["alpha_inf"]
    fg_orig_rtps = sealed_fg_rtps["chosen_test"]["alpha_rtps"]

    t10 = {}
    t10["GC_K8"] = eval_full(solver, data, obsstd, std, "GC", None, rad, gam,
                             gc_sealed_alpha, 0.0, 10, 10, "GC_K8_10t")
    t10["GC_RTPS_K8"] = eval_full(solver, data, obsstd, std, "GC", None, rad, gam,
                                  gc_ch["alpha_inf"], gc_ch["alpha_rtps"], 10, 10, "GC_RTPS_K8_10t")
    t10["FlowGC_v2_K8"] = eval_full(solver, data, obsstd, std, "FlowGC", model, 8.0, 1.0,
                                    fg_sealed_alpha, 0.0, 10, 10, "FlowGC_v2_K8_10t")
    t10["FlowGC_v2_RTPS_K8"] = eval_full(solver, data, obsstd, std, "FlowGC", model, 8.0, 1.0,
                                         fg_orig_inf, fg_orig_rtps, 10, 10, "FlowGC_v2_RTPS_K8_10t")
    if fg_rtps_5_6x6 is not None:
        t10["FlowGC_v2_RTPS_6x6_K8"] = eval_full(solver, data, obsstd, std, "FlowGC", model, 8.0, 1.0,
                                                 fg_ch["alpha_inf"], fg_ch["alpha_rtps"], 10, 10, "FlowGC_v2_RTPS_6x6_K8_10t")

    # Sanity assert: FlowGC + RTPS has 0 divergences and 0.0% negative humidity.
    for key in ("FlowGC_v2_K8", "FlowGC_v2_RTPS_K8"):
        r = t10[key]
        div_b = sum(len(x) for x in r["bivariate_steady_t11_30"]["diverged_cycles"])
        div_p = sum(len(x) for x in r["psi_only_steady_t11_30"]["diverged_cycles"])
        assert div_b == 0 and div_p == 0, f"Unexpected divergence in {key}: biv={div_b}, psi={div_p}"
        assert r["bivariate_steady_t11_30"]["neg_q_pct_mean"] == 0.0 or r["bivariate_steady_t11_30"]["neg_q_pct_mean"] < 1e-6

    comparisons_10t = {
        "FlowGC_RTPS_vs_GC_RTPS_biv": paired_traj_stats(
            t10["FlowGC_v2_RTPS_K8"]["per_traj_biv_nrmse"], t10["GC_RTPS_K8"]["per_traj_biv_nrmse"], seed=2026
        ),
        "FlowGC_RTPS_vs_GC_RTPS_psi_q": paired_traj_stats(
            t10["FlowGC_v2_RTPS_K8"]["per_traj_psi_q"], t10["GC_RTPS_K8"]["per_traj_psi_q"], seed=2027
        ),
        "FlowGC_RTPS_vs_GC_RTPS_4dt": paired_traj_stats(
            t10["FlowGC_v2_RTPS_K8"]["downstream_forecast"]["per_traj_4dt_nrmse"],
            t10["GC_RTPS_K8"]["downstream_forecast"]["per_traj_4dt_nrmse"], seed=2028
        ),
        "FlowGC_vs_GC_biv": paired_traj_stats(
            t10["FlowGC_v2_K8"]["per_traj_biv_nrmse"], t10["GC_K8"]["per_traj_biv_nrmse"], seed=2029
        ),
        "FlowGC_vs_GC_psi_q": paired_traj_stats(
            t10["FlowGC_v2_K8"]["per_traj_psi_q"], t10["GC_K8"]["per_traj_psi_q"], seed=2030
        ),
    }
    if "FlowGC_v2_RTPS_6x6_K8" in t10:
        comparisons_10t["FlowGC_RTPS_6x6_vs_GC_RTPS_biv"] = paired_traj_stats(
            t10["FlowGC_v2_RTPS_6x6_K8"]["per_traj_biv_nrmse"], t10["GC_RTPS_K8"]["per_traj_biv_nrmse"], seed=2031
        )
        comparisons_10t["FlowGC_RTPS_6x6_vs_GC_RTPS_psi_q"] = paired_traj_stats(
            t10["FlowGC_v2_RTPS_6x6_K8"]["per_traj_psi_q"], t10["GC_RTPS_K8"]["per_traj_psi_q"], seed=2032
        )
        comparisons_10t["FlowGC_RTPS_6x6_vs_GC_RTPS_4dt"] = paired_traj_stats(
            t10["FlowGC_v2_RTPS_6x6_K8"]["downstream_forecast"]["per_traj_4dt_nrmse"],
            t10["GC_RTPS_K8"]["downstream_forecast"]["per_traj_4dt_nrmse"], seed=2033
        )

    out = {
        "experiment": "B1: Matched GC-1999 CT + RTPS (K=8) & 10-trajectory 2D Moist-QG cycling",
        "runtime_seconds": time.time() - t0,
        "alpha_inf_grid": list(ALPHA_INF_GRID),
        "alpha_rtps_grid": list(ALPHA_RTPS_GRID),
        "gc_k8_params": {"radius": rad, "gamma": gam, "sealed_alpha_inf": gc_sealed_alpha},
        "sanity_check_gc_rtps0": {
            "nrmse": s0["analysis_combined_norm_rmse_mean"],
            "ssr": s0["spread_skill_ratio_mean"],
            "nrmse_diff": nrmse_diff,
            "ssr_diff": ssr_diff,
            "pass": True,
        },
        "gc_tuning_validation_only": gc_tuning,
        "fg_tuning_6x6_validation_only": fg_tuning,
        "table2_5traj_3psi": {
            "GC_RTPS_K8_chosen": gc_rtps_5,
            "GC_RTPS_K8_unconstrained": gc_uncon_5,
            "FlowGC_RTPS_K8_6x6_if_changed": fg_rtps_5_6x6,
        },
        "expanded_10traj": t10,
        "paired_comparisons_10traj": comparisons_10t,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")

    print("\n=== B1 SUMMARY (Table 2: 5 biv / 3 psi / 25 starts) ===", flush=True)
    print(f"GC+RTPS chosen (inf={gc_ch['alpha_inf']:.2f}, rtps={gc_ch['alpha_rtps']:.2f}): "
          f"biv={gc_rtps_5['bivariate_steady_t11_30']['analysis_combined_norm_rmse_mean']:.5f} "
          f"ssr={gc_rtps_5['bivariate_steady_t11_30']['spread_skill_ratio_mean']:.4f} "
          f"psi_q={gc_rtps_5['psi_only_steady_t11_30']['analysis_rmse_q_mean']:.5f} "
          f"4dT={gc_rtps_5['downstream_forecast']['4']['combined_norm_rmse']:.5f} "
          f"ACC={gc_rtps_5['downstream_forecast']['4']['acc_combined']:.5f}", flush=True)
    if gc_uncon_5:
        print(f"GC+RTPS uncon (inf={gc_uc['alpha_inf']:.2f}, rtps={gc_uc['alpha_rtps']:.2f}): "
              f"biv={gc_uncon_5['bivariate_steady_t11_30']['analysis_combined_norm_rmse_mean']:.5f} "
              f"ssr={gc_uncon_5['bivariate_steady_t11_30']['spread_skill_ratio_mean']:.4f} "
              f"psi_q={gc_uncon_5['psi_only_steady_t11_30']['analysis_rmse_q_mean']:.5f} "
              f"4dT={gc_uncon_5['downstream_forecast']['4']['combined_norm_rmse']:.5f}", flush=True)
    if fg_rtps_5_6x6:
        print(f"FG+RTPS 6x6 (inf={fg_ch['alpha_inf']:.2f}, rtps={fg_ch['alpha_rtps']:.2f}): "
              f"biv={fg_rtps_5_6x6['bivariate_steady_t11_30']['analysis_combined_norm_rmse_mean']:.5f} "
              f"ssr={fg_rtps_5_6x6['bivariate_steady_t11_30']['spread_skill_ratio_mean']:.4f} "
              f"psi_q={fg_rtps_5_6x6['psi_only_steady_t11_30']['analysis_rmse_q_mean']:.5f} "
              f"4dT={fg_rtps_5_6x6['downstream_forecast']['4']['combined_norm_rmse']:.5f} "
              f"ACC={fg_rtps_5_6x6['downstream_forecast']['4']['acc_combined']:.5f}", flush=True)
    print("\n=== B1 SUMMARY (Expanded 10 biv / 10 psi / 50 starts) ===", flush=True)
    for k, r in t10.items():
        print(f"{k:24s} biv={r['bivariate_steady_t11_30']['analysis_combined_norm_rmse_mean']:.5f} "
              f"ssr={r['bivariate_steady_t11_30']['spread_skill_ratio_mean']:.3f} "
              f"psi_q={r['psi_only_steady_t11_30']['analysis_rmse_q_mean']:.5f} "
              f"4dT={r['downstream_forecast']['4']['combined_norm_rmse']:.5f} "
              f"ACC={r['downstream_forecast']['4']['acc_combined']:.5f} "
              f"negQ={r['bivariate_steady_t11_30']['neg_q_pct_mean']:.4f}%", flush=True)
    for k, c in comparisons_10t.items():
        print(f"PAIR {k:34s}: rel={c['rel_pct']:+.2f}% wins={c['wins']}/{c['n_traj']} "
              f"p={c['wilcoxon_p']:.4g} CI95={c['bootstrap_ci95_diff']}", flush=True)
    print(f"Total runtime: {out['runtime_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
