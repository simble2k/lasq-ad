"""Run many (method, class, seed) jobs one after another, each in its own process; finished jobs are skipped, so it can be stopped and resumed.
python -m harness.suite --dataset realiad --methods ours_s2_64k patchcore_wrn50_1pct --seeds 0 1 2"""
import argparse
import subprocess
import sys

from .data import CLASSES
from .paths import ROOT
from .registry import METHODS

a = argparse.ArgumentParser()
a.add_argument("--dataset", required=True, choices=list(CLASSES))
a.add_argument("--methods", nargs="+", default=[m for m in METHODS if m != "tinyglass_released_ckpt"])
a.add_argument("--classes", nargs="*")
a.add_argument("--seeds", nargs="+", type=int, default=[0])
a.add_argument("--frame", default="full")
a.add_argument("--order", choices=["method", "class"], default="method", help="class = every method on one class, then the next class")
a.add_argument("--timeout", type=int, default=6 * 3600)
a.add_argument("flags", nargs="*", help="after --, passed to harness.run (e.g. --smoke --force)")
a = a.parse_args()
for seed in a.seeds:
    cs = a.classes or CLASSES[a.dataset]
    jobs = [(m, c) for m in a.methods for c in cs] if a.order == "method" else [(m, c) for c in cs for m in a.methods]
    for m, c in jobs:
        cmd = [sys.executable, "-W", "ignore", "-m", "harness.run", "--method", m, "--dataset", a.dataset, "--cls", c, "--frame", a.frame, "--seed", str(seed), *a.flags]
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=a.timeout)
            lines = [x for x in p.stdout.splitlines() if x.startswith(("[", "exists"))]
            print("\n".join(lines) or f"[crash] {m} {c} exit {p.returncode}: {p.stderr[-500:]}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[timeout] {m} {c}", flush=True)
