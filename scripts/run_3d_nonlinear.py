"""CLI for nonlinear and satellite-radiance observation operator experiments."""
from __future__ import annotations

import argparse
from pathlib import Path

from flowgc.runtime import bootstrap, output_dir
from flowgc.runners import nonlinear_3d


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlowGC nonlinear observation runner.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/nonlinear_3d"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.data = args.data.resolve()
    args.out = output_dir(args.out, args.data)
    dev = bootstrap(args.seed, args.device)
    nonlinear_3d.D = nonlinear_3d.DEVICE = dev
    nonlinear_3d.SEED = args.seed
    nonlinear_3d.ROOT = nonlinear_3d.P2 = nonlinear_3d.P2_DIR = args.data
    nonlinear_3d.CACHE72 = args.data / "wb2_ifs_ens_64x32_72h.pt"
    nonlinear_3d.OUT = args.out
    nonlinear_3d.Experiment(smoke=args.smoke).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
