"""Aggregate results/runs into one table per dataset. A method gets a mean only if ALL classes are done; smoke and failed runs are never averaged."""
import argparse
import json
from collections import defaultdict

import numpy as np

from .data import CLASSES
from .paths import RUNS

a = argparse.ArgumentParser()
a.add_argument("--dataset", required=True, choices=list(CLASSES))
a.add_argument("--frame", default="full")
a.add_argument("--partial", action="store_true", help="also show methods with missing classes, marked")
a = a.parse_args()
runs = defaultdict(dict)
for f in (RUNS / a.dataset / a.frame).glob("*/*.json"):
    try:
        r = json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        print("damaged result file, run it again:", f)
        continue
    if r["status"] == "ok" and not f.stem.endswith("_smoke"):
        runs[r["method"]][(r["cls"], r["seed"])] = r
need = set(CLASSES[a.dataset])
splits = defaultdict(set)
for d in runs.values():
    for (c, _), r in d.items():
        splits[c].add(r["split_sha256"])
assert all(len(v) == 1 for v in splits.values()), "methods were run on different splits"
K = ["image_auroc", "image_ap", "image_f1max", "pixel_auroc", "pixel_ap", "pixel_f1max", "aupro_30", "aupro_05"]
N = len(need)
print("| Method | Tier | classes | " + " | ".join(K) + f" | shared MiB | per class KiB | total for {N} classes MiB |")
print("|" + "---|" * (len(K) + 6))
for m, d in sorted(runs.items(), key=lambda x: next(iter(x[1].values()))["tier"]):
    have = {c for c, _ in d}
    if have != need and not a.partial:
        continue
    per = {k: np.mean([np.mean([r["metrics"][k] for (c2, _), r in d.items() if c2 == c]) for c in have]) for k in K}
    r0 = next(iter(d.values()))
    cb = np.mean([r["memory"]["class_bytes"] for r in d.values()])
    sh = r0["memory"]["shared_bytes"]
    print(f"| {m} | {r0['tier']} | {len(have)}/{N} | " + " | ".join(f"{100 * per[k]:.2f}" for k in K) + f" | {sh / 2**20:.1f} | {cb / 1024:.1f} | {(sh + N * cb) / 2**20:.1f} |")
