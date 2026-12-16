"""Paired comparison of one reference method with the others over the classes of a dataset.
python -m harness.compare --dataset realiad --ref ours_s2_64k --metric aupro_05"""
import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from .data import CLASSES
from .paths import RUNS


def holm(p):
    o = np.argsort(p)
    adj = np.maximum.accumulate([(len(p) - i) * p[j] for i, j in enumerate(o)])
    r = np.empty(len(p))
    r[o] = np.minimum(adj, 1)
    return r


def paired(d, margin, n=10_000, seed=0):
    """d = per-class differences in points. Classes are resampled, because they are the independent units of these benchmarks."""
    b = np.random.default_rng(seed).choice(d, (n, len(d))).mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    v = "equivalent" if -margin < lo and hi < margin else "better" if lo > 0 else "worse" if hi < 0 else "inconclusive"
    return d.mean(), lo, hi, (1.0 if not d.any() else wilcoxon(d).pvalue), int((d > 0).sum()), v


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", required=True, choices=list(CLASSES))
    a.add_argument("--ref", default="ours_s2_64k")
    a.add_argument("--metric", default="aupro_05")
    a.add_argument("--margin", type=float, default=0.5, help="equivalence margin in points")
    a = a.parse_args()
    v = defaultdict(lambda: defaultdict(list))
    for f in (RUNS / a.dataset / "full").glob("*/*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["status"] == "ok" and not f.stem.endswith("_smoke"):
            v[r["method"]][r["cls"]].append(100 * r["metrics"][a.metric])
    cs = CLASSES[a.dataset]
    full = {m: np.array([np.mean(d[c]) for c in cs]) for m, d in v.items() if set(d) == set(cs)}
    assert a.ref in full, f"{a.ref} has not finished all {len(cs)} classes"
    rows = [(m, x.mean(), *paired(full[a.ref] - x, a.margin)) for m, x in full.items() if m != a.ref]
    print(f"{a.dataset}, {a.metric}, {len(cs)} classes. {a.ref}: {full[a.ref].mean():.2f}. Difference = {a.ref} - method, 95% bootstrap interval over classes, Holm-adjusted Wilcoxon p\n")
    print("| Method | mean | difference | 95% interval | classes won | p (Holm) | verdict |\n|---|---|---|---|---|---|---|")
    for r, p in sorted(zip(rows, holm([r[5] for r in rows]) if rows else []), key=lambda t: -t[0][1]):
        print(f"| {r[0]} | {r[1]:.2f} | {r[2]:+.2f} | [{r[3]:+.2f}, {r[4]:+.2f}] | {r[6]}/{len(cs)} | {p:.4f} | {r[7]} |")


if __name__ == "__main__":
    main()
