"""CLI for adaptive/learned localization and generative DA baselines."""
from __future__ import annotations

import argparse
from pathlib import Path

from flowgc.models import generative
from flowgc.runners import baselines_local, cycling_rtps
from flowgc.runtime import bootstrap, output_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlowGC baselines runner.")
    p.add_argument("--suite", choices=("local", "heavy", "rtps"), default="local")
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/baselines"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs-inc", type=int, default=60)
    p.add_argument("--epochs-diffda", type=int, default=240)
    p.add_argument("--epochs-flowda", type=int, default=120)
    p.add_argument("--steps-per-epoch", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.data = args.data.resolve()
    args.out = output_dir(args.out, args.data)
    args.device = bootstrap(args.seed, args.device)
    if args.suite == "local":
        args.only = args.only or ["bh", "sec", "proj", "diffgc"]
        baselines_local.run(args)
    elif args.suite == "heavy":
        args.only = args.only or ["inc", "diffda", "flowda"]
        generative.run(args)
    else:
        cycling_rtps.D = cycling_rtps.DEVICE = args.device
        cycling_rtps.ROOT = args.data
        cycling_rtps.OUT = args.out
        cycling_rtps.OUT_JSON = args.out / ("cycling_rtps_smoke.json" if args.smoke else "cycling_rtps_metrics.json")
        cycling_rtps.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
