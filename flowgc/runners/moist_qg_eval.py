import numpy as np
import torch
from ..models.flowgc_2d import enkf_update
DEVICE=torch.device("cpu")
def sample_observations(truth: torch.Tensor, obs_std: torch.Tensor, both: bool,
                        generator: torch.Generator | None = None):
    b = truth.shape[0]
    mask = (torch.rand((b, 1, 64, 64), device=DEVICE, generator=generator) < 0.03).float().repeat(1, 2, 1, 1)
    if not both:
        mask[:, 1] = 0
    y = truth + torch.randn(truth.shape, device=DEVICE, generator=generator) * obs_std.view(1, 2, 1, 1)
    return y, mask


def normalized_rmse(pred: torch.Tensor, truth: torch.Tensor, std: torch.Tensor) -> dict:
    err = pred - truth
    per = torch.sqrt((err.square()).mean(dim=(2, 3))) / std.view(1, 2)
    return {"rmse_psi": float(torch.sqrt(err[:, 0].square().mean()).item()),
            "rmse_q": float(torch.sqrt(err[:, 1].square().mean()).item()),
            "norm_rmse_psi": float(per[:, 0].mean().item()),
            "norm_rmse_q": float(per[:, 1].mean().item()),
            "combined_norm_rmse": float((0.5 * per.sum(1)).mean().item()),
            "psi_only_rmse_q": float(torch.sqrt(err[:, 1].square().mean()).item())}


@torch.no_grad()
def validate_training_model(model, val, obs_std, std, generator=None):
    generator=torch.Generator(device=DEVICE).manual_seed(5041)
    scores = []
    for ix in range(60):
        xb = val["background"][ix:ix + 1].to(DEVICE)
        truth = val["truth"][ix:ix + 1].to(DEVICE)
        ens = val["ensemble"][ix:ix + 1, :8].to(DEVICE, dtype=torch.float32)
        y, mask = sample_observations(truth, obs_std, True, generator)
        u = model(xb, ens)
        pred, _ = enkf_update(xb, ens, y, mask, obs_std, "FlowGC", u=u)
        scores.append(0.5 * (((pred - truth) / std.view(1, 2, 1, 1)).square().mean(3).mean(2).sum(1)).item())
    return float(np.mean(scores))


def tune_gc(pool, obs_std, std, ks=(8,)):
    val = pool["val"]
    candidates = []
    for k in ks:
        best_tuned = (float("inf"), None, 1.0)
        best_cross = (float("inf"), None, None)
        for radius in (4, 6, 8, 10, 12, 14, 16, 20):
            for gamma in (1.0,):
                scores = []
                gen = torch.Generator(device=DEVICE).manual_seed(6000 + k)
                for ix in range(60):
                    xb, truth = val["background"][ix:ix+1].to(DEVICE), val["truth"][ix:ix+1].to(DEVICE)
                    ens = val["ensemble"][ix:ix+1, :k].to(DEVICE, dtype=torch.float32)
                    y, mask = sample_observations(truth, obs_std, True, gen)
                    p, _ = enkf_update(xb, ens, y, mask, obs_std, "GC", radius=radius, gamma=gamma)
                    scores.append(0.5 * (((p-truth)/std.view(1,2,1,1)).square().mean((2,3)).sum(1)).item())
                score = float(np.mean(scores))
                if score < best_tuned[0]: best_tuned = (score, radius, gamma)
            for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
                scores = []
                gen = torch.Generator(device=DEVICE).manual_seed(6000 + k)
                for ix in range(60):
                    xb, truth = val["background"][ix:ix+1].to(DEVICE), val["truth"][ix:ix+1].to(DEVICE)
                    ens = val["ensemble"][ix:ix+1, :k].to(DEVICE, dtype=torch.float32)
                    y, mask = sample_observations(truth, obs_std, True, gen)
                    p, _ = enkf_update(xb, ens, y, mask, obs_std, "GC", radius=radius, gamma=gamma)
                    scores.append(0.5 * (((p-truth)/std.view(1,2,1,1)).square().mean((2,3)).sum(1)).item())
                score = float(np.mean(scores))
                if score < best_cross[0]: best_cross = (score, radius, gamma)
        candidates.append({"k": k, "tuned": {"val_score": best_tuned[0], "radius": best_tuned[1], "gamma": 1.0},
                           "cross": {"val_score": best_cross[0], "radius": best_cross[1], "gamma": best_cross[2]}})
        print(f"[GC tune] K={k} tuned={best_tuned[1]} cross={best_cross[1]}/{best_cross[2]} val={best_cross[0]:.5f}", flush=True)
    return {x["k"]: x for x in candidates}


def compute_gates(m):
    a=m["main_comparisons"]["FlowGC_NetLoc_K8"]
    gc=m["main_comparisons"]["GC_1999_CrossTuned_K8"]
    improvement=1-a["both"]["combined_norm_rmse"]/gc["both"]["combined_norm_rmse"]
    one=a["both"]["lambda_min"]; sch=a["both"]["schur_min"]
    rate=100*sum(x < -1e-6 for x in one)/len(one)
    diagerr=m["algebra_self_test"]["diag_error"]
    gate1=rate==0 and min(sch)>=-1e-6 and diagerr<1e-6
    single_raw=m["single_obs"]["increments"]["FlowGC-NetLoc (K=8)"]
    single={"pcc_psi":single_raw["pcc_psi"],"pcc_q":single_raw["pcc_q"]}
    gcs=m["single_obs"]["increments"]["GC-1999 CrossTuned (K=8)"]
    gc_pcc={"pcc_psi":gcs["pcc_psi"],"pcc_q":gcs["pcc_q"]}
    gate2=improvement>=0.12 and single.get("pcc_psi",-2)>gc_pcc["pcc_psi"] and single.get("pcc_q",-2)>gc_pcc["pcc_q"]
    gc32=m["scaling"]["GC_1999_K32"]; gc64=m["scaling"]["GC_1999_K64"]
    candidates=[m["scaling"][f"FlowGC_NetLoc_K{k}"] for k in (8,12)]
    both_best=min(x["both"]["combined_norm_rmse"] for x in candidates)
    gc_large=min(gc32["both"]["combined_norm_rmse"],gc64["both"]["combined_norm_rmse"])
    q_best=min(x["psi_only"]["rmse_q"] for x in candidates)
    q_large=min(gc32["psi_only"]["rmse_q"],gc64["psi_only"]["rmse_q"])
    gate3=both_best<=gc_large and q_best<=q_large
    gate4=False; speed=None; matched=None
    for kk in (32,64):
        g=gc32 if kk==32 else gc64
        for fk in (8,12):
            f=m["scaling"][f"FlowGC_NetLoc_K{fk}"]
            if f["both"]["combined_norm_rmse"]<=g["both"]["combined_norm_rmse"]:
                ft=m["timings"][str(fk)]["total_cycle_saturated_ms"]["FlowGC_NetLoc"]
                gt=m["timings"][str(kk)]["total_cycle_saturated_ms"]["GC_1999"]
                if ft and gt:
                    da_ms=m["timings"]["da_methods"][f"FlowGC_K{fk}"]["da_update_time_ms"]
                    passed=gt/ft>=3 and da_ms<=20
                    if speed is None or (passed,gt/ft)>(gate4,speed):
                        speed=gt/ft
                        matched={"flow_k":fk,"gc_k":kk}
                        gate4=passed
    return {"Gate1_PSD":{"pass":bool(gate1),"psd_violation_rate_pct":rate,"min_lambda":min(one),"min_schur":min(sch),"diag_error":diagerr},
      "Gate2_K8_vs_CrossTuned_GC":{"pass":bool(gate2),"relative_rmse_reduction_pct":100*improvement,"single_obs_pcc_flowgc":single,"single_obs_pcc_gc":gc_pcc},
      "Gate3_small_vs_large_ensemble":{"pass":bool(gate3),"flowgc_k8_or_12_both_best":both_best,"gc_k32_or_64_both_best":gc_large,"flowgc_k8_or_12_psi_only_q_best":q_best,"gc_k32_or_64_psi_only_q_best":q_large},
      "Gate4_system_speedup":{"pass":bool(gate4),"speedup":speed,"matched":matched}}


def summary(records):
 out={}
 for n,tra in records.items():
  r=[x for t in tra for x in t if 11<=x["cycle"]<=30];out[n]={}
  for key in ("analysis_combined_norm_rmse","analysis_rmse_psi","analysis_rmse_q","forecast_combined_norm_rmse","spread_skill_ratio","neg_q_pct"):
   a=[x[key] for x in r if x.get(key) is not None];out[n][key+"_mean"]=float(np.mean(a)) if a else None;out[n][key+"_std"]=float(np.std(a,ddof=1 if len(a)>1 else 0)) if a else None
  out[n]["diverged_cycles"]=[[x["cycle"] for x in t if x["diverged"]] for t in tra]
 return out
