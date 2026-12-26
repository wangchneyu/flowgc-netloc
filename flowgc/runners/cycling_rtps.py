from __future__ import annotations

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

from ..moist_qg import MoistQGSolver
from ..models.flowgc_2d import FlowGCNetLocV2,physical_features_v2,physical_features,localization_tables,pair_localization,spatial_distances,gc_cross_kernel,enkf_update
from ..models.baselines import apply_rtps, ALPHA_INF_GRID, ALPHA_RTPS_GRID
from .moist_qg_eval import summary
from ..io_utils import atomic_save_json
N,S=4096,8192
def metric(p,t,std):
 e=p-t; n=(e.square().mean((2,3)).sqrt()/std.view(1,2)); return {"combined_norm_rmse":float(n.mean(1).mean()),"norm_rmse_psi":float(n[:,0].mean()),"norm_rmse_q":float(n[:,1].mean()),"rmse_psi":float(e[:,0].square().mean().sqrt()),"rmse_q":float(e[:,1].square().mean().sqrt())}
def gp(gc,k):
 x=gc[str(k)]["cross"]; return x["radius"],x["gamma"]
def mlfeat(x,e,m): return (physical_features(x,e)-m.feature_mean[None,:,None,None])/m.feature_std[None,:,None,None].clamp_min(1e-6)
@torch.no_grad()
def init_ens(solver,truth,k,seed,preheat_truth=False):
 torch.manual_seed(seed); z=solver.psi_to_zeta(truth[0]).expand(k,-1,-1).clone(); q=truth[1].expand(k,-1,-1).clone()
 z+=solver.sample_smooth_noise(k,5.,.45); q=(q+solver.sample_smooth_noise(k,5.,.10)).clamp_min(0)
 z,q=solver.integrate(z,q,80); ens=torch.stack((solver.zeta_to_psi(z),q),1)
 if preheat_truth:
  zt,qt=solver.integrate(solver.psi_to_zeta(truth[None,0]),truth[None,1].clamp_min(0),80); truth=torch.stack((solver.zeta_to_psi(zt)[0],qt[0]))
 return ens,truth
@torch.no_grad()
def update(ens,y,mask,obsstd,method,alpha,model,ml,radius=8.,gamma=1.,gen=None,noise_scale=1.):
 k=ens.shape[0]; mean=ens.mean(0,keepdim=True); inf=mean+alpha*(ens-mean); x_inf=inf.reshape(k,-1); a=x_inf-x_inf.mean(0,keepdim=True)
 idx=torch.where(mask.reshape(-1)>.5)[0]; states=torch.arange(S,device=D); do=spatial_distances(idx,idx); dg=spatial_distances(states,idx); co=idx//N; cg=states//N
 if method=="GC": lo=gc_cross_kernel(do,radius,gamma,co,co); lg=gc_cross_kernel(dg,radius,gamma,cg,co)
 elif method=="FlowGC":
  u=model(mean,inf[None]); lo=pair_localization(u,idx,idx); lg=pair_localization(u,states,idx)
 elif method=="Raw": lo=torch.ones_like(do); lg=torch.ones_like(dg)
 else:
  ea,eb=ml.embeddings(mean,inf[None],lambda x,e:mlfeat(x,e,ml)); from flowgc_models import make_unconstrained_localization
  lo=make_unconstrained_localization(ea[0],eb[0],idx,idx); lg=make_unconstrained_localization(ea[0],eb[0],states,idx)
 hx=a[:,idx]; pyy=hx.T@hx/(k-1); pxy=a.T@hx/(k-1); base=lo*pyy+torch.diag(obsstd[co].square()); jitter=1e-6
 lam=float(torch.linalg.eigvalsh((base+base.T)*.5).min()) if method=="ML" else None
 while True:
  try:
   noise=torch.randn((k,len(idx)),device=D,generator=gen)*obsstd[co]*noise_scale; noise-=noise.mean(0,keepdim=True)
   innovation=(y.reshape(-1)[idx][None]+noise-x_inf[:,idx]).T
   w=torch.linalg.solve((base+jitter*torch.eye(len(idx),device=D,dtype=base.dtype)).double(),innovation.double()).to(base.dtype)
   xa=(x_inf+((lg*pxy)@w).T).reshape(k,2,64,64)
   return xa,{"jitter":jitter,"lambda_min":lam}
  except RuntimeError:
   if method!="ML" or jitter>=1e-2:
    print("solve diagnostic",method,"finite",bool(torch.isfinite(base).all()),"range",float(torch.nan_to_num(base).min()),float(torch.nan_to_num(base).max()),"eig",float(torch.linalg.eigvalsh(torch.nan_to_num((base+base.T)*.5).double()).min()),flush=True); raise
   jitter=1e-3 if jitter<1e-3 else 1e-2

@torch.no_grad()
@torch.no_grad()
def run_cycles(
    solver: MoistQGSolver,
    xs: torch.Tensor,
    obsstd: torch.Tensor,
    std: torch.Tensor,
    model: FlowGCNetLocV2,
    alpha_inf: float,
    alpha_rtps: float,
    psi: bool = False,
    k: int = 8,
    save_starts: bool = False,
):
    name = "FlowGC_NetLoc_RTPS_K8"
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
                    a, dg = update(state, y, msk, obsstd, "FlowGC", alpha_inf, model, None, 8.0, 1.0, rg)
                    r["jitter"] = dg["jitter"]
                    r["lambda_min"] = dg["lambda_min"]
                    if not torch.isfinite(a).all():
                        raise RuntimeError("nonfinite analysis before RTPS")
                    # Apply RTPS using uninflated prior `state`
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

            # Advance truth + analysis ensemble 80 RK4 steps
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
    return {name: records}, starts


@torch.no_grad()
def tune_rtps(
    solver: MoistQGSolver,
    xval0: torch.Tensor,
    obsstd: torch.Tensor,
    std: torch.Tensor,
    model: FlowGCNetLocV2,
    k: int = 8,
):
    grid = []
    for alpha_inf in ALPHA_INF_GRID:
        for alpha_rtps in ALPHA_RTPS_GRID:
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
                    post, _ = update(ens, y, mask, obsstd, "FlowGC", alpha_inf, model, None, 8.0, 1.0, gen)
                    if not torch.isfinite(post).all():
                        raise RuntimeError("nonfinite analysis")
                    post = apply_rtps(ens, post, alpha_rtps)
                    post[:, 1].clamp_(min=0.0)
                    if not torch.isfinite(post).all():
                        raise RuntimeError("nonfinite after RTPS")
                except (RuntimeError, ValueError) as ex:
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
                f"[tune] inf={alpha_inf:.2f} rtps={alpha_rtps:.2f} "
                f"nrmse={row['val_steady_nrmse']} ssr={row['val_steady_ssr']} div={diverged}",
                flush=True,
            )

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
def run_downstream_forecast(solver, records_biv, starts, xs, mean, std):
    name = "FlowGC_NetLoc_RTPS_K8"
    xt = xs.to(D)
    z, q = solver.integrate(solver.psi_to_zeta(xt[:, 0]), xt[:, 1].clamp_min(0.0), 80)
    truth = [torch.stack((solver.zeta_to_psi(z), q), 1)]
    for _ in range(34):
        z, q = solver.integrate(solver.psi_to_zeta(truth[-1][:, 0]), truth[-1][:, 1].clamp_min(0.0), 80)
        truth.append(torch.stack((solver.zeta_to_psi(z), q), 1))

    init_list = []
    for ti in range(5):
        for cid in (10, 15, 20, 25, 30):
            initial = starts.get((ti, cid))
            if initial is None:
                continue
            ref = truth[cid - 1][ti : ti + 1]
            rec = records_biv[name][ti][cid - 1]
            e0 = abs(metric(initial[None], ref, std)["combined_norm_rmse"] - rec["analysis_combined_norm_rmse"])
            assert e0 < 1e-5, f"forecast init mismatch traj={ti} cyc={cid} err={e0}"
            init_list.append((ti, cid, initial))

    rows = {str(l): [] for l in range(1, 5)}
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
                rows[str(lead)].append({**m, "acc_psi": acc[0], "acc_q": acc[1], "acc_combined": sum(acc) / 2.0})
    return {
        **{
            str(l): ({k: float(np.mean([r[k] for r in rows[str(l)]])) for k in rows[str(l)][0]} if rows[str(l)] else None)
            for l in range(1, 5)
        },
        "valid_start_samples": len(init_list),
    }


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    print("Interpreter=" + sys.executable, flush=True)
    sealed = json.loads((ROOT / "verification_cycling" / "outputs" / "cycling_ood_metrics_v2.json").read_text(encoding="utf-8"))
    sealed_alpha = sealed["alpha_inf_tuning_validation_only"]["FlowGC_NetLoc_K8"]["alpha_inf"]
    sealed_k8 = sealed["bivariate_30_cycle"]["steady_t11_30"]["FlowGC_NetLoc_K8"]

    data = torch.load(ROOT / "diagnostics" / "outputs" / "moist_qg_data.pt", map_location="cpu", weights_only=True)
    std = data["std"].view(2).to(D)
    obsstd = 0.15 * data["dx_std"].view(2).to(D)
    model = FlowGCNetLocV2().to(D).eval()
    ckpt = torch.load(ROOT / "verification_cycling" / "outputs" / "FlowGC_NetLoc_v2.pt", map_location=D, weights_only=True)
    model.load_state_dict(ckpt["model"])
    solver = MoistQGSolver(device=D)

    # Sanity check: alpha_rtps=0.0 at sealed alpha_inf matches sealed FlowGC_NetLoc_K8
    rec0, _ = run_cycles(solver, data["x_true_test"][:5], obsstd, std, model, sealed_alpha, 0.0, psi=False, k=8)
    s0 = summary(rec0)["FlowGC_NetLoc_RTPS_K8"]
    nrmse_diff = abs(s0["analysis_combined_norm_rmse_mean"] - sealed_k8["analysis_combined_norm_rmse_mean"])
    ssr_diff = abs(s0["spread_skill_ratio_mean"] - sealed_k8["spread_skill_ratio_mean"])
    print(
        f"[sanity] rtps=0.0 alpha={sealed_alpha:.2f}: "
        f"nrmse={s0['analysis_combined_norm_rmse_mean']:.6f} (diff={nrmse_diff:.2e}), "
        f"ssr={s0['spread_skill_ratio_mean']:.6f} (diff={ssr_diff:.2e})",
        flush=True,
    )
    assert nrmse_diff < 1e-4 and ssr_diff < 1e-4, f"Sanity mismatch: nrmse_diff={nrmse_diff}, ssr_diff={ssr_diff}"

    # Validation-only grid search
    tuning = tune_rtps(solver, data["x_true_val"][0], obsstd, std, model, k=8)
    chosen = tuning["chosen"]
    print(f"[chosen] {chosen} (ssr_constraint={tuning['ssr_constraint_satisfied']})", flush=True)

    # Full test evaluation with chosen (alpha_inf, alpha_rtps)
    rec_biv, starts = run_cycles(
        solver, data["x_true_test"][:5], obsstd, std, model,
        chosen["alpha_inf"], chosen["alpha_rtps"], psi=False, k=8, save_starts=True,
    )
    rec_psi, _ = run_cycles(
        solver, data["x_true_test"][:3], obsstd, std, model,
        chosen["alpha_inf"], chosen["alpha_rtps"], psi=True, k=8, save_starts=False,
    )
    fc = run_downstream_forecast(solver, rec_biv, starts, data["x_true_test"][:5], data["mean"].to(D), std)
    sm_biv = summary(rec_biv)["FlowGC_NetLoc_RTPS_K8"]
    sm_psi = summary(rec_psi)["FlowGC_NetLoc_RTPS_K8"]

    # Also evaluate unconstrained_best if distinct
    uncon = tuning["unconstrained_best"]
    uncon_test = None
    if (uncon["alpha_inf"], uncon["alpha_rtps"]) != (chosen["alpha_inf"], chosen["alpha_rtps"]):
        rec_u, starts_u = run_cycles(
            solver, data["x_true_test"][:5], obsstd, std, model,
            uncon["alpha_inf"], uncon["alpha_rtps"], psi=False, k=8, save_starts=True,
        )
        rec_up, _ = run_cycles(
            solver, data["x_true_test"][:3], obsstd, std, model,
            uncon["alpha_inf"], uncon["alpha_rtps"], psi=True, k=8, save_starts=False,
        )
        fc_u = run_downstream_forecast(solver, rec_u, starts_u, data["x_true_test"][:5], data["mean"].to(D), std)
        uncon_test = {
            "params": uncon,
            "bivariate_steady_t11_30": summary(rec_u)["FlowGC_NetLoc_RTPS_K8"],
            "psi_only_steady_t11_30": summary(rec_up)["FlowGC_NetLoc_RTPS_K8"],
            "downstream_forecast": fc_u,
        }

    out = {
        "method": "FlowGC-NetLoc v2 + RTPS (Whitaker & Hamill 2012, gridwise)",
        "runtime_seconds": time.time() - t0,
        "sanity_check_rtps0": {
            "alpha_inf": sealed_alpha,
            "nrmse": s0["analysis_combined_norm_rmse_mean"],
            "ssr": s0["spread_skill_ratio_mean"],
            "nrmse_diff_vs_sealed": nrmse_diff,
            "ssr_diff_vs_sealed": ssr_diff,
            "pass": True,
        },
        "sealed_references": {
            "FlowGC_v2_K8_biv_nrmse": sealed_k8["analysis_combined_norm_rmse_mean"],
            "FlowGC_v2_K8_ssr": sealed_k8["spread_skill_ratio_mean"],
            "GC_CT_K8_biv_nrmse": sealed["bivariate_30_cycle"]["steady_t11_30"]["GC_1999_CrossTuned_K8"]["analysis_combined_norm_rmse_mean"],
            "GC_CT_K8_ssr": sealed["bivariate_30_cycle"]["steady_t11_30"]["GC_1999_CrossTuned_K8"]["spread_skill_ratio_mean"],
            "FlowGC_v2_K8_psi_q": sealed["psi_only_30_cycle"]["steady_t11_30"]["FlowGC_NetLoc_K8"]["analysis_rmse_q_mean"],
            "GC_CT_K8_psi_q": sealed["psi_only_30_cycle"]["steady_t11_30"]["GC_1999_CrossTuned_K8"]["analysis_rmse_q_mean"],
            "FlowGC_v2_K8_fc4_nrmse": sealed["downstream_forecast"]["FlowGC_NetLoc_K8"]["4"]["combined_norm_rmse"],
            "FlowGC_v2_K8_fc4_acc": sealed["downstream_forecast"]["FlowGC_NetLoc_K8"]["4"]["acc_combined"],
        },
        "tuning_validation_only": tuning,
        "chosen_test": {
            "alpha_inf": chosen["alpha_inf"],
            "alpha_rtps": chosen["alpha_rtps"],
            "bivariate_steady_t11_30": sm_biv,
            "psi_only_steady_t11_30": sm_psi,
            "downstream_forecast": fc,
        },
        "unconstrained_best_test": uncon_test,
    }
    atomic_save_json(out,OUT_JSON)
    print(
        f"[DONE chosen] inf={chosen['alpha_inf']:.2f} rtps={chosen['alpha_rtps']:.2f} "
        f"biv={sm_biv['analysis_combined_norm_rmse_mean']:.5f} "
        f"ssr={sm_biv['spread_skill_ratio_mean']:.4f} "
        f"psi_q={sm_psi['analysis_rmse_q_mean']:.5f} "
        f"fc4_err={fc['4']['combined_norm_rmse']:.5f} "
        f"fc4_acc={fc['4']['acc_combined']:.5f} "
        f"neg_q={sm_biv['neg_q_pct_mean']:.4f}% "
        f"div={sum(map(len, sm_biv['diverged_cycles'])) + sum(map(len, sm_psi['diverged_cycles']))} "
        f"time={out['runtime_seconds']:.1f}s",
        flush=True,
    )
