"""Experiment B4: Pure-CPU circular moving-block bootstrap CIs and paired effect sizes.

Reads ONLY sealed JSON outputs (strictly read-only):
  - phase2_real_atm/outputs/phase2a_v2_metrics.json (182 days, 2-day stride)
  - phase2b_highres_240x121/outputs/phase2b_highres_metrics.json (91 days, 4-5-day stride)
  - phase3_multilevel_13L/outputs/phase3_13L_metrics.json (89 days, NeuralGCM-ENS 13L)

Writes:
  - <out>/b4_blocked_stats.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import argparse
from scipy.stats import wilcoxon

SEED = 2026
N_BOOT = 10000
BLOCK_SIZES = (1, 3, 5, 7)


def circular_mbb_indices(n: int, block_len: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Return (n_boot, n) indices for circular moving-block bootstrap."""
    if block_len <= 1:
        return rng.integers(0, n, size=(n_boot, n))
    n_blocks = math.ceil(n / block_len)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    return idx.reshape(n_boot, n_blocks * block_len)[:, :n]


def paired_blocked_stats(cand_daily, ref_daily, cand_headline: float, ref_headline: float,
                         primary_b: int, seed_offset: int = 0) -> dict:
    a = np.asarray(cand_daily, dtype=np.float64)
    b = np.asarray(ref_daily, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and len(a) >= 20
    assert np.isfinite(a).all() and np.isfinite(b).all()

    diff = b - a  # positive => candidate better (lower NRMSE)
    n = len(a)
    mean_diff = float(diff.mean())
    std_diff = float(diff.std(ddof=1))
    dz = float(mean_diff / std_diff) if std_diff > 0 else float("inf")
    wins = int((diff > 0).sum())
    ties = int((diff == 0).sum())
    w_p = float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(diff != 0) else 1.0
    rel_daily_pct = float(100.0 * mean_diff / b.mean())
    rel_headline_pct = float(100.0 * (1.0 - cand_headline / ref_headline))

    # Lag-1 autocorrelation of daily paired differences (diagnostic for synoptic dependence).
    if std_diff > 0:
        dc = diff - mean_diff
        lag1_acf = float((dc[:-1] * dc[1:]).sum() / (dc * dc).sum())
    else:
        lag1_acf = 0.0

    ci_by_b = {}
    for bl in BLOCK_SIZES:
        rng = np.random.default_rng(SEED + seed_offset + bl * 97)
        idx = circular_mbb_indices(n, bl, N_BOOT, rng)
        d_boot = diff[idx].mean(axis=1)
        b_boot = b[idx].mean(axis=1)
        r_boot = 100.0 * d_boot / b_boot
        ci_by_b[f"b{bl}"] = {
            "diff_ci95": [float(x) for x in np.percentile(d_boot, [2.5, 97.5])],
            "rel_pct_ci95": [float(x) for x in np.percentile(r_boot, [2.5, 97.5])],
            "excludes_zero": bool(np.percentile(d_boot, 2.5) > 0 or np.percentile(d_boot, 97.5) < 0),
        }

    return {
        "n_days": n,
        "cand_headline": float(cand_headline),
        "ref_headline": float(ref_headline),
        "cand_daily_mean": float(a.mean()),
        "ref_daily_mean": float(b.mean()),
        "paired_diff_mean": mean_diff,
        "paired_diff_std": std_diff,
        "paired_cohen_dz": dz,
        "lag1_acf_diff": lag1_acf,
        "rel_headline_pct": rel_headline_pct,
        "rel_daily_pct": rel_daily_pct,
        "wins": wins,
        "ties": ties,
        "wilcoxon_p": w_p,
        "primary_block_len": primary_b,
        "primary_diff_ci95": ci_by_b[f"b{primary_b}"]["diff_ci95"],
        "primary_rel_pct_ci95": ci_by_b[f"b{primary_b}"]["rel_pct_ci95"],
        "primary_excludes_zero": ci_by_b[f"b{primary_b}"]["excludes_zero"],
        "block_sensitivity": ci_by_b,
    }


def main():
    parser = argparse.ArgumentParser(description="Circular moving-block bootstrap CIs and paired Cohen's dz.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing experiment outputs.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/revision_controls/outputs).")
    args = parser.parse_args()
    ROOT = args.root.resolve()
    OUT = (args.out if args.out is not None else ROOT / "revision_controls" / "outputs").resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    OUT_JSON = OUT / "b4_blocked_stats.json"
    out = {
        "method": "Circular moving-block bootstrap (10,000 resamples, seed=2026); diff = ref - cand (positive = candidate better)",
        "block_lengths": list(BLOCK_SIZES),
        "datasets": {},
    }

    # --- 1) 5.625 deg ECMWF IFS-ENS (182 days, 2-day stride => primary b=5 ~ 10-day window) ---
    p2a = json.loads((ROOT / "phase2_real_atm" / "outputs" / "phase2a_v2_metrics.json").read_text(encoding="utf-8"))
    d2a = {}
    pairs_2a = [
        ("FlowGC_K8_vs_GC_K8", "FlowGC_NetLoc_3D_K8", "GC_3D_Separable_CrossTuned_K8"),
        ("FlowGC_K8_vs_woFlowContext_K8", "FlowGC_NetLoc_3D_K8", "w_o_FlowContext_K8"),
        ("FlowGC_K8_vs_woNonSep_K8", "FlowGC_NetLoc_3D_K8", "w_o_3D_NonSeparable_K8"),
        ("FlowGC_K8_vs_woCrossVar_K8", "FlowGC_NetLoc_3D_K8", "w_o_CrossVarDecouple_K8"),
        ("woFlowContext_K8_vs_GC_K8", "w_o_FlowContext_K8", "GC_3D_Separable_CrossTuned_K8"),
        ("FlowGC_K25_vs_GC_K50", "FlowGC_NetLoc_3D_K25", "GC_3D_Separable_CrossTuned_K50"),
    ]
    for si, sc in enumerate(("IGRA_Real_Network", "IGRA_NoMoisture_CrossVar", "UpperAir_500_to_850_Tilt")):
        for pi, proto in enumerate(("A", "B")):
            rows = p2a["tables"][proto][sc]
            for xi, (label, cand, ref) in enumerate(pairs_2a):
                for mi, (metric, dkey, hkey) in enumerate([
                    ("global", "daily_nrmse", "combined_norm_rmse"),
                    ("active", "daily_active_nrmse", "da_active_norm_rmse"),
                ]):
                    key = f"{sc}__Proto{proto}__{label}__{metric}"
                    d2a[key] = paired_blocked_stats(
                        rows[cand][dkey], rows[ref][dkey],
                        rows[cand][hkey], rows[ref][hkey],
                        primary_b=5, seed_offset=1000 * si + 100 * pi + 10 * xi + mi,
                    )
    out["datasets"]["ifs_5p625_182d"] = {
        "n_days": 182, "stride_days": 2, "primary_block_len": 5, "primary_window_days": 10, "pairs": d2a
    }

    # --- 2) 1.5 deg ECMWF IFS-ENS (91 days, 4-5-day stride => primary b=3 ~ 12-15-day window) ---
    p2b = json.loads((ROOT / "phase2b_highres_240x121" / "outputs" / "phase2b_highres_metrics.json").read_text(encoding="utf-8"))
    d2b = {}
    for si, sc in enumerate(("IGRA_Real_Network", "IGRA_NoMoisture_CrossVar", "UpperAir_500_to_850_Tilt")):
        for pi, proto in enumerate(("A", "B")):
            rows = p2b["tables"][proto][sc]
            for xi, (label, cand, ref) in enumerate(pairs_2a):
                c_arr = np.asarray(rows[cand]["daily_nrmse"], dtype=np.float64)
                r_arr = np.asarray(rows[ref]["daily_nrmse"], dtype=np.float64)
                assert c_arr.shape == (91, 3) and r_arr.shape == (91, 3)
                for mi, (metric, c_vec, r_vec, hkey) in enumerate([
                    ("global", c_arr[:, 0], r_arr[:, 0], "combined_norm_rmse"),
                    ("active", c_arr[:, 1], r_arr[:, 1], "da_active_norm_rmse"),
                    ("east_asia", c_arr[:, 2], r_arr[:, 2], "east_asia_norm_rmse"),
                    ("850hPa", rows[cand]["daily_850"], rows[ref]["daily_850"], "low_level_850_nrmse"),
                ]):
                    key = f"{sc}__Proto{proto}__{label}__{metric}"
                    d2b[key] = paired_blocked_stats(
                        c_vec, r_vec,
                        rows[cand][hkey], rows[ref][hkey],
                        primary_b=3, seed_offset=10000 + 1000 * si + 100 * pi + 10 * xi + mi,
                    )
    out["datasets"]["ifs_1p5_91d"] = {
        "n_days": 91, "stride_days": 4.5, "primary_block_len": 3, "primary_window_days": 13.5,
        "note": "daily_nrmse has 3 columns: [global, da_active, east_asia]; daily_850 is 850hPa.",
        "pairs": d2b,
    }

    # --- 3) 13-level NeuralGCM-ENS (89 days => primary b=5) ---
    p3 = json.loads((ROOT / "phase3_multilevel_13L" / "outputs" / "phase3_13L_metrics.json").read_text(encoding="utf-8"))
    d3 = {}
    pairs_3 = [
        ("FlowGC_K8_vs_GC_K8", "Full_FlowGC_13L_K8", "GC_13L_CrossTuned_K8", ("global", "active", "BL", "Jet", "Stratosphere")),
        ("FlowGC_K8_vs_woNonSep_K8", "Full_FlowGC_13L_K8", "w/o_3D_NonSeparable_13L_K8", ("global", "active", "BL", "Jet", "Stratosphere")),
        ("FlowGC_K8_vs_woVertShear_K8", "Full_FlowGC_13L_K8", "w/o_VerticalShearFeat_K8", ("global", "BL", "Jet")),
        ("FlowGC_K25_vs_GC_K50", "Full_FlowGC_13L_K25", "GC_13L_CrossTuned_K50", ("global", "active")),
    ]
    for si, sc in enumerate(("Full_13L_IGRA", "UpperToBL_Extrap", "LowerToJet_Extrap")):
        for pi, proto in enumerate(("A", "B")):
            rows = p3["tables"][proto][sc]
            for xi, (label, cand, ref, fields) in enumerate(pairs_3):
                for mi, fld in enumerate(fields):
                    key = f"{sc}__Proto{proto}__{label}__{fld}"
                    d3[key] = paired_blocked_stats(
                        rows[cand]["daily"][fld], rows[ref]["daily"][fld],
                        rows[cand][fld], rows[ref][fld],
                        primary_b=5, seed_offset=20000 + 1000 * si + 100 * pi + 10 * xi + mi,
                    )
    out["datasets"]["ngcm_13L_89d"] = {
        "n_days": 89, "primary_block_len": 5, "pairs": d3
    }

    # Verify b=1 CI matches sealed Phase 3B i.i.d. bootstrap CI closely.
    ref_comp = p3["comparisons"]["A"]["Full_13L_IGRA"]["Full_FlowGC_13L vs GC_13L_CrossTuned"]["global"]
    our_b1 = d3["Full_13L_IGRA__ProtoA__FlowGC_K8_vs_GC_K8__global"]["block_sensitivity"]["b1"]["diff_ci95"]
    ci_err = max(abs(our_b1[0] - ref_comp["bootstrap_ci95"][0]), abs(our_b1[1] - ref_comp["bootstrap_ci95"][1]))
    assert ci_err < 5e-4, f"b=1 CI sanity check mismatch: {our_b1} vs {ref_comp['bootstrap_ci95']}"
    out["sanity_check_p3_b1_ci_max_err"] = float(ci_err)

    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")

    # Compact summary printout
    print(f"Saved {OUT_JSON} (b=1 CI sanity max err = {ci_err:.2e})")
    highlights = [
        ("ifs_5p625_182d", "IGRA_Real_Network__ProtoA__FlowGC_K8_vs_GC_K8__global"),
        ("ifs_5p625_182d", "IGRA_Real_Network__ProtoB__FlowGC_K8_vs_GC_K8__global"),
        ("ifs_5p625_182d", "IGRA_Real_Network__ProtoA__FlowGC_K8_vs_woFlowContext_K8__global"),
        ("ifs_5p625_182d", "IGRA_Real_Network__ProtoA__woFlowContext_K8_vs_GC_K8__global"),
        ("ifs_5p625_182d", "UpperAir_500_to_850_Tilt__ProtoA__FlowGC_K8_vs_woNonSep_K8__global"),
        ("ifs_5p625_182d", "IGRA_Real_Network__ProtoA__FlowGC_K25_vs_GC_K50__global"),
        ("ifs_5p625_182d", "IGRA_Real_Network__ProtoB__FlowGC_K25_vs_GC_K50__global"),
        ("ifs_1p5_91d", "IGRA_Real_Network__ProtoA__FlowGC_K8_vs_GC_K8__global"),
        ("ifs_1p5_91d", "IGRA_Real_Network__ProtoB__FlowGC_K8_vs_GC_K8__global"),
        ("ifs_1p5_91d", "IGRA_Real_Network__ProtoA__FlowGC_K8_vs_woFlowContext_K8__global"),
        ("ifs_1p5_91d", "UpperAir_500_to_850_Tilt__ProtoA__FlowGC_K8_vs_woNonSep_K8__850hPa"),
        ("ifs_1p5_91d", "IGRA_Real_Network__ProtoA__FlowGC_K25_vs_GC_K50__global"),
        ("ngcm_13L_89d", "Full_13L_IGRA__ProtoA__FlowGC_K8_vs_GC_K8__global"),
        ("ngcm_13L_89d", "Full_13L_IGRA__ProtoA__FlowGC_K8_vs_woNonSep_K8__global"),
        ("ngcm_13L_89d", "UpperToBL_Extrap__ProtoA__FlowGC_K8_vs_woNonSep_K8__BL"),
        ("ngcm_13L_89d", "LowerToJet_Extrap__ProtoA__FlowGC_K8_vs_woNonSep_K8__Jet"),
        ("ngcm_13L_89d", "Full_13L_IGRA__ProtoA__FlowGC_K8_vs_woNonSep_K8__Stratosphere"),
        ("ngcm_13L_89d", "Full_13L_IGRA__ProtoA__FlowGC_K25_vs_GC_K50__global"),
    ]
    print(f"{'Dataset/Pair':78s} {'rel%':>7s} {'dz':>6s} {'acf1':>5s} {'b_prim rel% CI95':>20s} {'b1 rel% CI95':>20s} {'wins':>8s}")
    for ds, k in highlights:
        r = out["datasets"][ds]["pairs"][k]
        bp = r["primary_rel_pct_ci95"]
        b1 = r["block_sensitivity"]["b1"]["rel_pct_ci95"]
        print(f"{ds+':'+k[:58]:78s} {r['rel_headline_pct']:+6.3f}% {r['paired_cohen_dz']:+6.2f} {r['lag1_acf_diff']:+5.2f} "
              f"[{bp[0]:+6.3f},{bp[1]:+6.3f}] [{b1[0]:+6.3f},{b1[1]:+6.3f}] {r['wins']:3d}/{r['n_days']}")


if __name__ == "__main__":
    main()
