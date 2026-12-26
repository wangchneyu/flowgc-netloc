"""CLI for 2D Moist-QG training and RTPS online cycling."""
from __future__ import annotations

import argparse
from pathlib import Path

from flowgc.runtime import bootstrap, output_dir
from flowgc.runners import cycling_rtps, moist_qg_train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlowGC 2D Moist-QG runner.")
    p.add_argument("--mode", choices=("train", "rtps"), default="train")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/2d_moist_qg"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.data = args.data.resolve()
    args.out = output_dir(args.out, args.data)
    args.device = bootstrap(args.seed, args.device)
    if args.mode == "train":
        moist_qg_train.train(args)
    else:
        cycling_rtps.D = cycling_rtps.DEVICE = args.device
        cycling_rtps.ROOT = args.data
        cycling_rtps.OUT = args.out
        cycling_rtps.OUT_JSON = args.out / ("cycling_rtps_smoke.json" if args.smoke else "cycling_rtps_metrics.json")
        cycling_rtps.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
