# FlowGC-NetLoc

**Flow-Dependent Multi-Scale Schur–Gram Neural Localization for Ensemble Data Assimilation (PyTorch)**

FlowGC-NetLoc is a pluggable, end-to-end differentiable PyTorch localization module for ensemble Kalman filtering (EnKF). By constructing a multi-scale Gram matrix modulated by compactly supported Gaspari–Cohn kernels (using 3D Euclidean chordal distance on $\mathbb{S}^2$), it guarantees by construction:

- **Exact Positive Semidefiniteness (PSD)** on $\mathbb{S}^2 \times \mathbb{R}_+$ and $\mathbb{R}^d$ ($d \le 3$), ensuring unconditional Cholesky factorization of $\mathbf{S} = \mathbf{\Lambda}_{oo} \circ \hat{\mathbf{P}}_{yy} + \mathbf{R} \succ 0$.
- **Exact Unit Diagonal** ($\Lambda_{a,a} = 1$).
- **Exact Compact Support Cutoff** ($\Lambda_{a,b} = 0$ for $d > 2L_{\max}$).
- **Translation / Zonal Rotation Equivariance** (no global pooling, no self-attention, no longitude coordinates).
- **Matrix-Free Implicit PSD-Cholesky Solver** (Algorithm 1), avoiding materialization of $D \times M$ matrices.

## Installation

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
| `"2d"` | Periodic Moist-QG ($64 \times 64$) | 8,192 | 1 |
| `"3d_5p625"` | Global sphere ($32 \times 64$) | 30,720 | 3 (500–850 hPa) |
| `"3d_13l"` | Global sphere ($32 \times 64$) | 133,120 | 13 (50–1000 hPa) |
| `"3d_1p5"` | Global sphere ($121 \times 240$) | 435,600 | 3 (500–850 hPa) |

## Repository Structure

```text
flowgc-netloc/
├── flowgc/              # Core installable PyTorch package
│   ├── api.py           # Pluggable FlowGCLocalizer nn.Module
│   ├── kernels.py       # FP64 Horner Gaspari–Cohn & chordal geometry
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
│   ├── models/          # 2D, 3D, 13L, nonlinear & baseline architectures
│   └── runners/         # Training, evaluation & ablation runners
├── scripts/             # Clean CLI entrypoints
├── examples/            # Runnable quickstart scripts
└── tests/               # Standalone unit & invariant test suite
```

## Tests

```bash
python -m unittest discover -s tests -v
```

All tests are self-contained (synthetic tensors, CPU-friendly, no external datasets required).

## License

MIT License. See [LICENSE](LICENSE).
