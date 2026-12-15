"""Unified CLI entrypoint for compressing SubspaceAD-G across MVTec AD, VisA, and Real-IAD.

Examples:
    python -m experiments.run_subspacead_g --dataset dev27 --out-dir ./outputs/subspacead_g
    python -m experiments.run_subspacead_g --dataset realiad --out-dir ./outputs/subspacead_g
    python -m experiments.run_subspacead_g --dataset all --out-dir ./outputs/subspacead_g
    python -m experiments.run_subspacead_g --dataset all --smoke-test --out-dir ./outputs/smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def _ensure_repo_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


_ensure_repo_on_path()

from experiments import run_subspacead_g_dev27, run_subspacead_g_realiad  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified SubspaceAD-G (DINOv2-G/14, 672 px) compression runner.")
    p.add_argument(
        "--dataset",
        default="all",
        choices=["mvtec_ad", "visa", "dev27", "realiad", "all"],
        help="Target benchmark suite (default: all = MVTec AD + VisA + Real-IAD, 57 classes).",
    )
    p.add_argument("--out-dir", default="./outputs/subspacead_g", help="Root output directory.")
    p.add_argument("--data-root", default="./datasets", help="Local dataset cache root for MVTec AD / VisA.")
    p.add_argument("--realiad-root", default="", help="Optional existing Real-IAD root directory (skips HF download).")
    p.add_argument("--categories", default="", help="Optional comma-separated category subset.")
    p.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples (default: 10000).")
    p.add_argument("--no-resume", action="store_true", help="Ignore cached checkpoints and re-run.")
    p.add_argument("--smoke-test", action="store_true", help="Fast synthetic CPU verification.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_root = Path(args.out_dir)

    if args.dataset in ("mvtec_ad", "visa", "dev27", "all"):
        dev_ds = "mvtec_ad,visa" if args.dataset in ("dev27", "all") else args.dataset
        dev_argv = [
            "--datasets", dev_ds,
            "--data-root", args.data_root,
            "--out-dir", str(out_root / "dev27"),
            "--bootstrap", str(args.bootstrap),
        ]
        if args.categories.strip():
            dev_argv += ["--categories", args.categories.strip()]
        if args.no_resume:
            dev_argv.append("--no-resume")
        if args.smoke_test:
            dev_argv.append("--smoke-test")
        rc = run_subspacead_g_dev27.main(dev_argv)
        if rc != 0:
            return rc

    if args.dataset in ("realiad", "all"):
        ri_argv = [
            "--out-dir", str(out_root / "realiad"),
            "--bootstrap", str(args.bootstrap),
        ]
        if args.realiad_root.strip():
            ri_argv += ["--realiad-root", args.realiad_root.strip()]
        if args.categories.strip():
            ri_argv += ["--categories", args.categories.strip()]
        if args.no_resume:
            ri_argv.append("--no-resume")
        if args.smoke_test:
            ri_argv.append("--smoke-test")
        rc = run_subspacead_g_realiad.main(ri_argv)
        if rc != 0:
            return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
