# FlowGC-NetLoc

[![PyPI](https://img.shields.io/pypi/v/flowgc-netloc)](https://pypi.org/project/flowgc-netloc/)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Flow-Dependent Multi-Scale Schur–Gram Neural Localization for Small-Ensemble Data Assimilation (PyTorch)**

FlowGC-NetLoc is a lightweight, equivariant, end-to-end differentiable localization operator for the exact Ensemble Kalman Filter (EnKF). Parameterized as a multi-scale Schur–Gram product of $\ell_2$-normalized dynamical embeddings with compact Gaspari–Cohn (GC-1999) bases under chordal distance on $\mathbb{S}^2$ (and separable $\mathbb{S}^1 \times \mathbb{S}^1$ chordal product on $\mathbb{T}^2$), it guarantees by construction (Theorem 3.1):

- **Exact Positive Semidefiniteness (PSD)** in real arithmetic on $\mathbb{S}^2 \times \mathbb{R}_+$ (3D Euclidean chordal distance), $\mathbb{R}^d$ ($d \le 3$, Euclidean), and $\mathbb{T}^2 = \mathbb{S}^1 \times \mathbb{S}^1$ (separable $\mathbb{S}^1$ chordal product `torus_chordal_kernel`, now the default 2D kernel in `flowgc.models.flowgc_2d.localization_tables`), yielding `0.0%` empirical FP32 PSD and Cholesky failures across all tested regimes.
- **Exact Unit Diagonal** ($\Lambda_{a,a} = 1$ in real arithmetic via `F.normalize`, dividing by $\max(\|\tilde{\mathbf{u}}_a\|_2, \epsilon)$ whenever $\|\tilde{\mathbf{u}}_a\|_2 \ge \epsilon$).
- **Exact Compact Support Cutoff** ($\Lambda_{a,b} = 0$ for $d > 2L_{\max}$).
- **Translation / Zonal Rotation Equivariance** (no global pooling, no self-attention, no longitude coordinates).
- **Matrix-Free Implicit PSD-Cholesky Solver** (Algorithm 1), avoiding $D \times M$ allocation while retaining $O(M^2)$ storage and $O(M^3)$ factorization for the observation innovation matrix $\mathbf{S}$.

## Headline Results

All numbers match the finalized 28-page manuscript (22 tables; TF32 disabled, causal splits, zero PSD / Cholesky failures for FlowGC-NetLoc across every evaluation):

| Benchmark | Key Result vs. Cross-Tuned GC-1999 | PSD / Cholesky Fail | Compute / Memory |
| :--- | :--- | ---: | :--- |
| **2D Moist-QG** ($\mathbb{S}^1{\times}\mathbb{S}^1$ chordal, $D{=}8{,}192$) | `0.13138` vs. `0.15172` (**-13.41%** at $K{=}8$); $K{=}12$ (`0.12625`) beats GC $K{=}64$ (`0.12642`) | **0.0%** (ML: 70% / 40%) | **10.78×** cross-$K$ cycle speedup (`70.39` vs. `759.16 ms`) |
| **2D 30-Cycle Online DA** (RTPS $11{\times}6$ / $8{\times}4$) | `-11.58%` biv. (`SSR 0.83`), `-18.0%` $4\Delta T$ (5 traj.); 10 traj.: `-7.32%` RTPS, `-5.77%` no-RTPS ($p{=}0.037$), `-6.67%` $\psi$-only $q$ ($p{=}0.0039$) | **0.0%** div. / `0.0000%` neg. $q$ | Zero-shot 1%–10% OOD beats GC at every density |
| **5.625° IFS-ENS 72h** ($D{=}30{,}720$, 182 days) | `0.8614` vs. `0.8879` (**+30.66%–37.71%** rel. DA gain; 182/182 days); $K{=}25$ beats GC $K{=}50$ (Proto A) | **0.0%** (ML: 100%) | `16.98 ms` end-to-end (`15.15 ms` pre-cached) |
| **1.5° IFS-ENS 72h** ($D{=}435{,}600$, 91 days) | `0.9092` vs. `0.9318` (**+45.06%–54.52%** rel. DA gain; 91/91 days); East Asia `+5.65%`; $K{=}25$ beats GC $K{=}50$ (Proto A & B East Asia) | **0.0%** (ML: 100%) | `48.59 ms`, `1.29 GiB` peak VRAM |
| **Equal-Capacity `w/o MultiScale`** ($S{=}1, r_s{=}32$) | `Full` ($S{=}4$) beats equal-capacity GC-optimal single scale by **+5.87%** (2D), **+2.484%** (`5.625°`, 179/182), **+1.989%** (`1.5°`, 90/91) | **0.0%** | Matched params (`154K / 329K / 332K`) & epochs (`45 / 50 / 40`) |
| **13-Level `NeuralGCM-ENS`** ($D{=}133{,}120$, 89 days) | `+51.97%–94.61%` rel. DA gain (89/89 days); 3D non-separability amplifies **3.84×** globally (**10.52×** stratosphere) vs. controlled 3L subset | **0.0%** (ML: 100%) | `23.1–25.5 ms`, `2.02 GiB` peak VRAM |
| **3D Balance & Prob. Calibration** (App. J, `5.625°`/`1.5°`, $K{=}8$) | Improves all 5 increment balance metrics vs. GC-3D; val-tuned RTPS restores $\mathrm{SSR}_{\mathrm{adj}}{\approx}0.98\text{--}1.02$, sweeps GC-3D on `fCRPS` (`182/182`, `91/91` days) & beats `FlowDA` ($n{=}16$); `bal_match` cuts `rel_hyd` by **-23.5%** on Pareto frontier | **0.0%** (all balance variants) | Post-hoc FP64 + 10-ep fine-tune (`1.15 GiB`) |

## Installation

```bash
pip install flowgc-netloc
```

The PyPI distribution bundles the PyTorch library and trainable presets without pretrained `.pt` checkpoints; pass external checkpoints via `FlowGCLocalizer.from_pretrained(...)`.

For local development from source:

```bash
pip install -e .
```

## Quick Start

```python
import torch
from flowgc import FlowGCLocalizer

localizer = FlowGCLocalizer(preset="3d_5p625", device="cuda")
# Or load trained weights:
# localizer = FlowGCLocalizer.from_pretrained("3d_5p625", checkpoint="path/to/ckpt.pt", device="cuda")

xb = torch.randn(5, 3, 32, 64, device="cuda")
ens = xb.unsqueeze(0) + 0.1 * torch.randn(8, 5, 3, 32, 64, device="cuda")
obs_sites = torch.arange(0, 160, device="cuda")
obs_values = torch.randn(15 * len(obs_sites), device="cuda")

x_analysis, delta_x, diag = localizer.assimilate(
    xb, ens, obs_values, obs_sites=obs_sites, return_diagnostics=True
)
psd_audit = localizer.audit_psd(xb, ens, obs_sites=obs_sites)
```

Runnable examples are included in [`examples/`](examples/):

```bash
python examples/quickstart_3d_da.py
python examples/quickstart_2d_qg.py
```

## Supported Presets

| Preset | Domain / Resolution | State Size $D$ | Levels |
| :--- | :--- | ---: | ---: |
| `"2d"` | Periodic Moist-QG ($\mathbb{S}^1{\times}\mathbb{S}^1$ chordal, $64 \times 64$) | 8,192 | 1 |
| `"3d_5p625"` | Global sphere ($32 \times 64$) | 30,720 | 3 (500–850 hPa) |
| `"3d_13l"` | Global sphere ($32 \times 64$) | 133,120 | 13 (50–1000 hPa) |
| `"3d_1p5"` | Global sphere ($121 \times 240$) | 435,600 | 3 (500–850 hPa) |

## Repository Structure

```text
flowgc-netloc/
├── flowgc/              # Core installable PyTorch package
│   ├── api.py           # Pluggable FlowGCLocalizer nn.Module
│   ├── kernels.py       # FP64 Horner Gaspari–Cohn & S^2 / S^1xS^1 chordal geometry
│   ├── geometry.py      # Globe & lazy Cartesian ObservationNetwork
│   ├── features.py      # Equivariant physical & baroclinic features
│   ├── solvers.py       # Implicit PSD-Cholesky & tiled Algorithm 1
│   ├── highres.py       # High-resolution 1.5° matrix-free operators
│   ├── moist_qg.py      # 2D Moist-QG rfft2 pseudospectral solver
│   ├── metrics.py       # Area-weighted NRMSE, spectra, paired stats
│   ├── plotting.py      # Publication figure utilities
│   ├── runtime.py       # FP32/TF32=0 guard & deterministic seeding
│   ├── io_utils.py      # Atomic JSON/Torch IO & SHA-256 helpers
│   ├── obs/             # Nonlinear & radiance observation operators
│   ├── models/          # 2D (default chordal), 3D, 13L, nonlinear & baseline models
│   └── runners/         # Training, evaluation & ablation runners
├── scripts/             # Clean CLI entrypoints
│   ├── controls/        # Revision control & robustness benchmarks
│   └── ablations/       # Equal-capacity full-epoch single-scale (S=1, r_s=32) ablations
├── examples/            # Runnable quickstart scripts
└── tests/               # Standalone unit & invariant test suite
```

## Control & Equal-Capacity Ablation Benchmarks

All scripts accept `--root` and `--out` CLI flags (zero hardcoded local paths):

### `scripts/controls/`
- `run_2d_torus_psd.py`: 2D Moist-QG unconditionally PSD $\mathbb{S}^1 \times \mathbb{S}^1$ chordal product kernel (strictly positive exact 2D FFT eigenvalues at all 4 scales incl. $L_4=22$; `0.13138` vs. `0.15172` GC-Chordal, `-13.41%`).
- `run_2d_chordal_cycling.py`: Finalized $\mathbb{S}^1 \times \mathbb{S}^1$ chordal 2D cycling protocol with symmetric matched validation-only grids (`11×6` bivariate, `8×4` $\psi$-only), 10-trajectory / 50-start statistics (`-7.32%` RTPS, `-5.77%` no-RTPS, `-6.67%` $\psi$-only $q$), and `1%–10%` zero-shot density OOD.
- `run_gc_rtps_control.py`: Matched `GC-1999 CT + RTPS` vs. `FlowGC v2 + RTPS` control harness.
- `run_ngcm_3l_control.py`: Controlled within-`NeuralGCM-ENS` 3-level (`500/700/850 hPa`) vs. 13-level (`50–1000 hPa`) depth comparison isolating 3D non-separability (`3.84×` global, `2.58×` shared 3-level, `3.46×` BL, `4.13×` jet, `10.52×` stratosphere).
- `run_blocked_stats.py`: Pure-CPU circular moving-block bootstrap 95% CIs (`b=5` / `b=3`), lag-1 difference ACF, and paired Cohen's $d_z$.
- `run_3d_balance_and_prob_diag.py`: Post-hoc FP64 3D extratropical dynamical balance (geostrophic, hydrostatic/hypsometric, thermal-wind, divergence/vorticity) and Protocol B $K{=}8$ probabilistic calibration (`CRPS`, `fCRPS`, `SSR_adj`, raw and val-tuned RTPS) for Tables 20–21.
- `run_balance_loss_study.py`: Controlled 10-epoch `5.625°` differentiable hydrostatic/geostrophic soft-constraint Pareto study (`ctrl_w0`, `bal_match`, `bal_inc_mild`, `bal_hybrid`) for Table 22.

### `scripts/ablations/`
- `run_2d_single_scale_r32.py`: Equal-capacity 2D `w/o MultiScale` (`S=1, r_s=32, L*=8.0`, 154,241 params, 45 ep).
- `run_3d_5p625_single_scale_r32.py`: Equal-capacity `5.625°` `w/o MultiScale` (`S=1, r_s=32, L_h=1000 km, L_v=0.35`, 328,993 params, 50 ep).
- `run_3d_1p5_single_scale_r32.py`: Equal-capacity `1.5°` `w/o MultiScale` (`S=1, r_s=32, L_h=1000 km, L_v=0.35`, 332,449 params, 40 ep).

## Tests

```bash
python -m unittest discover -s tests -v
```

All tests are self-contained (synthetic tensors, CPU-friendly, no external datasets required).

## Citation

```bibtex
@misc{wang2026flowgcnetloc,
  title={FlowGC-NetLoc: Flow-Dependent Multi-Scale Schur--Gram Neural Localization for Small-Ensemble Data Assimilation},
  author={Wang, Chenyu},
  year={2026},
  url={https://github.com/wangchneyu/flowgc-netloc}
}
```

## License

MIT License. See [LICENSE](LICENSE).
