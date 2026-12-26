"""CLI for 3D global atmosphere benchmarks (5.625 deg and 1.5 deg)."""
from __future__ import annotations

import argparse
from pathlib import Path

from flowgc.runtime import bootstrap, output_dir
from flowgc.runners import global_3d, highres_3d


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlowGC 3D global atmosphere runner.")
    p.add_argument("--res", choices=("5.625", "1.5"), default="5.625")
    p.add_argument("--lead", type=int, choices=(24, 72), default=72)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/global_3d"))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.data = args.data.resolve()
    args.out = output_dir(args.out, args.data)
    dev = bootstrap(args.seed, args.device)
    if args.res == "5.625":
        global_3d.D = global_3d.DEVICE = dev
        global_3d.SEED = args.seed
        global_3d.ROOT = global_3d.SRC = global_3d.P2 = global_3d.P2_DIR = args.data
        global_3d.OUT = args.out
        global_3d.CACHE = args.data / "wb2_ifs_ens_64x32_72h.pt"
        global_3d.REG = args.out / "regression_24h.json"
        global_3d.REPORT = args.out / "global_3d_metrics.json"
        global_3d.run(args.lead)
    else:
        highres_3d.D = highres_3d.DEVICE = dev
        highres_3d.SEED = args.seed
        highres_3d.ROOT = highres_3d.SRC = highres_3d.P2 = highres_3d.P2_DIR = args.data
        highres_3d.OUT = args.out
        highres_3d.REPORT = args.out / "highres_3d_metrics.json"
        highres_3d.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
