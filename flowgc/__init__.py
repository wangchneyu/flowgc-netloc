"""FlowGC-NetLoc: Pluggable Flow-Dependent Schur-Gram Neural Localization (PyTorch)."""

from .api import FlowGCLocalizer, PRESETS
from .geometry import Globe, Network, ObservationNetwork
from .kernels import chordal, gaspari, gaspari_cohn, torus_chordal_1d, torus_chordal_kernel
from .runtime import bootstrap, output_dir
from .solvers import SolveSPD, audit, fast_flowgc_update, fast_gc_update, solve

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "FlowGCLocalizer",
    "PRESETS",
    "Globe",
    "Network",
    "ObservationNetwork",
    "SolveSPD",
    "audit",
    "bootstrap",
    "chordal",
    "fast_flowgc_update",
    "fast_gc_update",
    "gaspari",
    "gaspari_cohn",
    "output_dir",
    "solve",
    "torus_chordal_1d",
    "torus_chordal_kernel",
]
