"""CLI for 13-level global atmosphere scaling experiments."""
from __future__ import annotations

import argparse
from pathlib import Path

from flowgc.runtime import bootstrap, output_dir
from flowgc.runners import multilevel_13l


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlowGC 13-level atmosphere runner.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/multilevel_13l"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.data = args.data.resolve()
    args.out = output_dir(args.out, args.data)
    dev = bootstrap(args.seed, args.device)
    multilevel_13l.D = multilevel_13l.DEVICE = dev
    multilevel_13l.SEED = args.seed
    multilevel_13l.ROOT = args.data
    multilevel_13l.CACHE = args.data / "cache_13L"
    multilevel_13l.OUT = args.out
    multilevel_13l.Experiment(smoke=args.smoke).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
