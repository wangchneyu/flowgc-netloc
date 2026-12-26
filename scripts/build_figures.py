"""Headless CLI for generating publication figures from benchmark JSON outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from flowgc.plotting import (
    plot_highres_3d_tilt,
    plot_highres_scaling_psd,
    plot_moistqg_scaling,
    plot_moistqg_single_obs,
)
from flowgc.runtime import output_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build FlowGC publication figures (headless CPU).")
    p.add_argument("--moistqg-json", type=Path, default=None)
    p.add_argument("--highres-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    p.add_argument("--figs", nargs="+", choices=("1", "2", "10", "11", "all"), default=["all"])
    p.add_argument("--style", choices=("pub", "verified"), default="pub")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = output_dir(args.out_dir)
    selected = {"1", "2", "10", "11"} if "all" in args.figs else set(args.figs)
    if selected & {"1", "2"} and args.moistqg_json is not None:
        data = json.loads(args.moistqg_json.read_text(encoding="utf-8"))
        if "1" in selected:
            plot_moistqg_single_obs(data, out_dir / "fig1_moistqg_single_obs.png", args.style)
        if "2" in selected:
            plot_moistqg_scaling(data, out_dir / "fig2_moistqg_scaling.png", args.style)
    if selected & {"10", "11"} and args.highres_json is not None:
        data = json.loads(args.highres_json.read_text(encoding="utf-8"))
        if "10" in selected:
            plot_highres_3d_tilt(data, out_dir / "fig10_highres_3d_tilt.png", args.style)
        if "11" in selected:
            plot_highres_scaling_psd(data, out_dir / "fig11_highres_scaling_psd.png", args.style)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
