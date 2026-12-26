"""CLI for hyperparameter sensitivity sweeps."""
from __future__ import annotations

import argparse
from pathlib import Path

from flowgc.runtime import bootstrap, output_dir
from flowgc.runners import sensitivity


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlowGC hyperparameter sensitivity runner.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/sensitivity"))
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--style", choices=("pub", "verified"), default="pub")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.data = args.data.resolve()
    args.out = output_dir(args.out, args.data)
    args.device = bootstrap(args.seed, args.device)
    sensitivity.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
