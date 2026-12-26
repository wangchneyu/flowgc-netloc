"""Shared publication-grade plotting helpers and data-driven ICML figure builders.

Pure CPU, headless Agg backend, zero hardcoded workspace paths, single JSON parse
per figure call, and unified editorial palette matching the ICML 2027 manuscript.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# Unified manuscript editorial palette
FLOWGC = "#A63429"     # Deep muted crimson (FlowGC primary)
GC = "#2B5B84"         # Steel slate blue (Gaspari-Cohn)
UNCONST = "#B87A2D"    # Muted amber/ochre (Unconstrained ML)
TEAL = "#1E6B68"       # Deep muted teal (secondary scaling)
SAGE = "#4D7B68"       # Muted sage green
PLUM = "#6D5678"       # Muted plum
CHARCOAL = "#3F4A54"   # Charcoal slate
SLATE = "#5B6770"      # Neutral slate gray
GRID = "#DEE2E6"
TEXT = "#1F2428"
SPINE = "#2B2B2B"


def apply_style(style: str = "pub") -> None:
    """Configure global Matplotlib defaults for publication or verification plots."""
    if style not in ("pub", "verified"):
        raise ValueError(f"Unsupported style: {style!r}")
    base = {
        "font.family": "DejaVu Sans",
        "font.size": 8.0 if style == "pub" else 8.5,
        "axes.titlesize": 8.6 if style == "pub" else 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0 if style == "pub" else 8.5,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.72,
        "axes.labelcolor": TEXT,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "legend.fontsize": 6.9,
        "legend.frameon": style == "verified",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
    plt.rcParams.update(base)


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean editorial spine and grid styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linestyle="--", linewidth=0.55, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def ema_anchored(ys: list[float] | np.ndarray, alpha: float = 0.22, anchor_head: int = 1) -> np.ndarray:
    """Exponential moving average preserving the first `anchor_head` points."""
    arr = np.asarray(ys, dtype=np.float64)
    out = arr.copy()
    for i in range(anchor_head, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def smooth_curve(ys: list[float] | np.ndarray, alpha: float = 0.22, anchor_head: int = 1) -> np.ndarray:
    """Anchored EMA followed by a gentle 1-2-1 smoothing pass."""
    sm = ema_anchored(ys, alpha=alpha, anchor_head=anchor_head)
    if len(sm) >= 3:
        out = sm.copy()
        out[1:-1] = 0.25 * sm[:-2] + 0.50 * sm[1:-1] + 0.25 * sm[2:]
        return out
    return sm


def _panel_title(ax: plt.Axes, tag: str, title: str) -> None:
    ax.set_title(f"{tag}  {title}", loc="left", pad=6.5, fontsize=8.4, fontweight="bold", color=TEXT)


def _pad_limits(values: list[float] | np.ndarray, pad_frac: float = 0.12) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    span = max(hi - lo, 1e-6)
    return lo - pad_frac * span, hi + pad_frac * span


def plot_moistqg_scaling(data: dict[str, Any], out_path: Path, style: str = "pub") -> Path:
    """Build 2D Moist-QG zero-shot scaling & compute-accuracy Pareto figure."""
    apply_style(style)
    ks_gc = sorted(int(k.split("_K")[1]) for k in data["scaling"] if k.startswith("GC_1999_K"))
    ks_fg = sorted(int(k.split("_K")[1]) for k in data["scaling"] if k.startswith("FlowGC_NetLoc_K"))

    gc_both = [data["scaling"][f"GC_1999_K{k}"]["both"]["combined_norm_rmse"] for k in ks_gc]
    fg_both = [data["scaling"][f"FlowGC_NetLoc_K{k}"]["both"]["combined_norm_rmse"] for k in ks_fg]
    gc_ms = [data["timings"][str(k)]["total_cycle_saturated_ms"]["GC_1999"] for k in ks_gc]
    fg_ms = [data["timings"][str(k)]["total_cycle_saturated_ms"]["FlowGC_NetLoc"] for k in ks_fg]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.25), gridspec_kw={"wspace": 0.25})
    ylim = _pad_limits(gc_both + fg_both, 0.14)

    style_axes(ax1, "y")
    ax1.axhline(gc_both[-1], color=CHARCOAL, ls=":", lw=0.85, zorder=1)
    ax1.plot(ks_gc, gc_both, color=GC, marker="o", ms=4.3, lw=1.55,
             markeredgecolor="white", markeredgewidth=0.4, label="GC-1999 CrossTuned")
    ax1.plot(ks_fg, fg_both, color=FLOWGC, marker="s", ms=4.5, lw=1.65,
             markeredgecolor="white", markeredgewidth=0.4, label="FlowGC-NetLoc (zero-shot)")
    ax1.set_xscale("log")
    ax1.set_xticks(ks_gc)
    ax1.set_xticklabels([str(k) for k in ks_gc])
    ax1.minorticks_off()
    ax1.set_ylim(*ylim)
    ax1.set_xlabel("Ensemble size $K$")
    ax1.set_ylabel("Combined NRMSE (Both-Obs)")
    _panel_title(ax1, "(a)", "Zero-shot ensemble scaling")
    ax1.legend(loc="upper right")

    style_axes(ax2, "y")
    ax2.plot(gc_ms, gc_both, color=GC, marker="o", ms=4.3, lw=1.55,
             markeredgecolor="white", markeredgewidth=0.4, label="GC-1999 CrossTuned")
    ax2.plot(fg_ms, fg_both, color=FLOWGC, marker="s", ms=4.5, lw=1.65,
             markeredgecolor="white", markeredgewidth=0.4, label="FlowGC-NetLoc (zero-shot)")
    ax2.set_xscale("log")
    ax2.minorticks_off()
    ax2.set_ylim(*ylim)
    ax2.set_xlabel("End-to-end GPU cycle time (ms, log scale)")
    ax2.set_ylabel("Combined NRMSE (Both-Obs)")
    _panel_title(ax2, "(b)", "Compute-accuracy Pareto frontier")
    ax2.legend(loc="upper right")

    fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.165)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_moistqg_single_obs(data: dict[str, Any], out_path: Path, style: str = "pub") -> Path:
    """Build 2D Moist-QG single-observation impulse comparison figure."""
    apply_style(style)
    so = data["single_obs"]
    inc = so["increments"]
    bg_psi = np.asarray(so["background_psi"], dtype=np.float64)
    obs_y, obs_x = float(so["obs_y"]), float(so["obs_x"])
    keys = [
        ("GT_Ens200", "GT Ens-200"),
        ("Raw_EnKF_K8", "Raw EnKF (K=8)"),
        ("GC_1999_CrossTuned_K8", "GC-1999 CT (K=8)"),
        ("Unconstrained_ML_Loc_K8", "Unconst. ML (K=8)"),
        ("FlowGC_NetLoc_K8", "FlowGC-NetLoc (K=8)"),
    ]
    present = [(k, lbl) for k, lbl in keys if k in inc]
    n_col = len(present)
    v_psi = max(float(np.max(np.abs(inc[k]["psi"]))) for k, _ in present)
    v_q = max(float(np.max(np.abs(inc[k]["q"]))) for k, _ in present)

    fig, axes = plt.subplots(2, n_col, figsize=(2.15 * n_col, 4.15), squeeze=False)
    for j, (key, label) in enumerate(present):
        for row, (field, vmax, cmap) in enumerate((("psi", v_psi, "RdBu_r"), ("q", v_q, "BrBG"))):
            ax = axes[row, j]
            arr = np.asarray(inc[key][field], dtype=np.float64)
            im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax)
            if row == 0:
                ax.contour(bg_psi, levels=5, colors="#2B2B2B", linewidths=0.4, alpha=0.45)
                ax.set_title(label, fontsize=7.6, fontweight="bold",
                             color=FLOWGC if key == "FlowGC_NetLoc_K8" else TEXT)
            ax.plot(obs_x, obs_y, marker="*", ms=6.0, color="#E6B800", markeredgecolor="#2B2B2B", mew=0.4)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(r"$\delta\psi$" if row == 0 else r"$\delta q$", fontsize=8.5, fontweight="bold")
            if j == n_col - 1:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.subplots_adjust(left=0.045, right=0.955, top=0.89, bottom=0.04, wspace=0.08, hspace=0.10)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_highres_3d_tilt(data: dict[str, Any], out_path: Path, style: str = "pub") -> Path:
    """Build 1.5 deg single-observation Z850 horizontal + vertical tilt figure."""
    apply_style(style)
    so = data["single_obs"]
    lon_off = np.asarray(so["lon_offset_deg"], dtype=np.float64)
    lat_vals = np.asarray(so["lat_deg"], dtype=np.float64)
    levels = np.asarray(so["levels_hpa"], dtype=np.float64)
    panels = [
        ("IFS_ENS50", "IFS-ENS 50"),
        ("GC_K8", "GC K8"),
        ("FlowGC_HiRes_K8", "FlowGC HiRes K8"),
    ]
    present = [(k, lbl) for k, lbl in panels if k in so["fields"]]
    v_max = max(float(np.max(np.abs(so["fields"][k]["slice_850"]))) for k, _ in present)

    fig, axes = plt.subplots(2, len(present), figsize=(2.75 * len(present), 4.25), squeeze=False)
    for j, (key, label) in enumerate(present):
        s850 = np.asarray(so["fields"][key]["slice_850"], dtype=np.float64)
        xz = np.asarray(so["fields"][key]["lon_pressure"], dtype=np.float64)
        im0 = axes[0, j].pcolormesh(lon_off, lat_vals, s850, cmap="RdBu_r", vmin=-v_max, vmax=v_max, shading="auto")
        axes[0, j].set_title(label, fontsize=8.0, fontweight="bold",
                             color=FLOWGC if key == "FlowGC_HiRes_K8" else TEXT)
        im1 = axes[1, j].pcolormesh(lon_off, levels, xz, cmap="RdBu_r", vmin=-v_max, vmax=v_max, shading="auto")
        axes[1, j].set_ylim(levels.max(), levels.min())
        axes[1, j].set_xlabel("Longitude offset (deg)")
        if j == 0:
            axes[0, j].set_ylabel("Latitude (deg N)")
            axes[1, j].set_ylabel("Pressure (hPa)")
        else:
            axes[0, j].set_yticklabels([])
            axes[1, j].set_yticklabels([])
        if j == len(present) - 1:
            fig.colorbar(im0, ax=axes[:, j], fraction=0.04, pad=0.04)

    fig.subplots_adjust(left=0.085, right=0.92, top=0.89, bottom=0.11, wspace=0.10, hspace=0.22)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_highres_scaling_psd(data: dict[str, Any], out_path: Path, style: str = "pub") -> Path:
    """Build unified-palette 1.5 deg scaling & 91-day eigenvalue audit figure."""
    apply_style(style)
    tb_a = data["tables"]["A"]["IGRA_Real_Network"]
    tb_b = data["tables"]["B"]["IGRA_Real_Network"]
    gc_ks = sorted(int(k.split("_K")[1]) for k in tb_a if k.startswith("GC_3D_Separable_CrossTuned_K"))
    fg_ks = sorted(int(k.split("_K")[1]) for k in tb_a if k.startswith("FlowGC_NetLoc_3D_K"))

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(10.25, 3.38),
        gridspec_kw={"wspace": 0.28, "width_ratios": [1.0, 1.0, 1.12]},
    )

    for ax, tb, title in (
        (ax1, tb_a, r"Proto A: fixed $\bar{\mathbf{x}}_{50}$"),
        (ax2, tb_b, r"Proto B: own $\bar{\mathbf{x}}_K$"),
    ):
        style_axes(ax, "y")
        all_vals: list[float] = []
        for prefix, color, label in (
            ("GC_3D_Separable_CrossTuned_K", GC, "GC"),
            ("FlowGC_NetLoc_3D_K", FLOWGC, "FlowGC"),
        ):
            ks = gc_ks if prefix.startswith("GC_") else fg_ks
            for metric, ls, mk, mname in (
                ("combined_norm_rmse", "-", "o", "global"),
                ("da_active_norm_rmse", "--", "s", "active"),
                ("east_asia_norm_rmse", ":", "^", "East Asia"),
            ):
                ys = [tb[f"{prefix}{k}"][metric] for k in ks]
                all_vals.extend(ys)
                ax.plot(ks, ys, color=color, ls=ls, marker=mk, ms=3.7, lw=1.45,
                        markeredgecolor="white", markeredgewidth=0.35, label=f"{label} {mname}")
        ax.set_xscale("log")
        ax.set_xticks(gc_ks)
        ax.set_xticklabels([str(k) for k in gc_ks])
        ax.minorticks_off()
        ax.set_ylim(*_pad_limits(all_vals, 0.08))
        ax.set_xlabel("Ensemble members $K$")
        _panel_title(ax, "(a)" if ax is ax1 else "(b)", title)
    ax1.set_ylabel("Area-weighted NRMSE")

    fg_d = tb_a["FlowGC_NetLoc_3D_K8"]["diagnostics"]
    uc_d = tb_a["Unconstrained_ML_3D_K8"]["diagnostics"]
    days = np.arange(1, len(fg_d) + 1)
    style_axes(ax3, "y")
    ax3.set_yscale("symlog", linthresh=1e-10)
    fg_lam = np.array([d["lambda_min"] for d in fg_d], dtype=np.float64)
    fg_sch = np.array([d["schur_min"] for d in fg_d], dtype=np.float64)
    uc_lam = np.array([d["lambda_min"] for d in uc_d], dtype=np.float64)
    uc_sch = np.array([d["schur_min"] for d in uc_d], dtype=np.float64)
    ax3.set_ylim(-4.0e6, 2.0e-1)
    ax3.set_yticks([-1e5, -1e2, -1e-2, -1e-6, 0.0, 1e-2])
    ax3.set_yticklabels([r"$-10^{5}$", r"$-10^{2}$", r"$-10^{-2}$", r"$-10^{-6}$", r"$0$", r"$10^{-2}$"])
    ax3.minorticks_off()
    ax3.axhspan(-4.0e6, 0.0, color=UNCONST, alpha=0.05, zorder=0)
    ax3.axhline(-1e-6, color=SPINE, ls=":", lw=0.85, zorder=2)
    ax3.scatter(days, fg_lam, s=9, marker="o", color=FLOWGC, alpha=0.85, linewidths=0)
    ax3.scatter(days, fg_sch, s=11, marker="x", color=FLOWGC, alpha=0.80, linewidths=0.7)
    ax3.scatter(days, uc_lam, s=9, marker="o", color=UNCONST, alpha=0.85, linewidths=0)
    ax3.scatter(days, uc_sch, s=11, marker="x", color=UNCONST, alpha=0.80, linewidths=0.7)
    ax3.set_xlim(0, len(days) + 1)
    ax3.set_xlabel("Blind-test day index")
    ax3.set_ylabel("Minimum eigenvalue (symlog)")
    _panel_title(ax3, "(c)", r"Proto A ($K$=8): $\circ$ loc., $\times$ Schur")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.33, 0.992),
               ncol=2, handlelength=2.1, columnspacing=1.2, fontsize=6.4)
    fig.text(0.815, 0.968,
             f"FlowGC: PSD {tb_a['FlowGC_NetLoc_3D_K8']['psd_violation_pct']:.1f}% | "
             f"Cholesky {tb_a['FlowGC_NetLoc_3D_K8']['cholesky_fail_pct']:.1f}%",
             ha="center", va="top", fontsize=6.3, fontweight="bold", color=FLOWGC)
    fig.text(0.815, 0.922,
             f"Unconst. ML: PSD {tb_a['Unconstrained_ML_3D_K8']['psd_violation_pct']:.1f}% | "
             f"Cholesky {tb_a['Unconstrained_ML_3D_K8']['cholesky_fail_pct']:.1f}%",
             ha="center", va="top", fontsize=6.3, fontweight="bold", color=UNCONST)

    fig.subplots_adjust(left=0.058, right=0.988, top=0.785, bottom=0.155)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def sensitivity(result: dict[str, Any], out_path: Path, style: str = "pub") -> Path:
    """Plot Phase 3C sensitivity overview into `out_path`."""
    apply_style(style)
    cfgs = result.get("configs", {})
    names = list(cfgs.keys())
    gains = [cfgs[n].get("rel_da_skill_gain_pct", 0.0) for n in names]
    fig, ax = plt.subplots(figsize=(max(6.4, 0.65 * len(names)), 3.6))
    style_axes(ax, "y")
    colors = [UNCONST if n == "scales_1" else FLOWGC for n in names]
    ax.bar(np.arange(len(names)), gains, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(20.0, color=GC, ls="--", lw=0.9, label="S=4 gain threshold (+20%)")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=32, ha="right", fontsize=6.8)
    ax.set_ylabel("Relative DA Skill Gain (%)")
    ax.set_title("Phase 3C Hyperparameter Sensitivity (K=8, Proto A)", fontweight="bold")
    ax.legend(handles=[Line2D([0], [0], color=GC, ls="--", lw=0.9, label="S=4 threshold (+20%)")])
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
