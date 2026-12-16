"""One entry point per stage, used by the Colab notebook (works locally as well). Every stage skips finished jobs.
python -m harness.pipeline quick | smoke | repro | dev | ablation | lock | realiad | realiad_c1 | status   [--methods ...] [--classes ...] [--seeds ...]"""
from . import paths  # isort: skip

import argparse
import json
import shutil
import subprocess
import sys
import time

from .data import CLASSES
from .parts import classes as share
from .paths import REALIAD, ROOT, RUNS
from .registry import METHODS
from .run import finished
from .version import code_hashes

COMPACT = ["ours_s2_64k", "ours_bplus_256k", "patchcore_edge", "patchcore_lite_paper", "patchcore_lite_official", "padim_edge", "padim_lite",
           "patchcore_wrn50_1pct", "subspacead_g", "local_subspace_b", "anomalydino_s", "adit_small", "adit_base", "procon", "rad", "stfpm_mbv2"]                   # no training, or a few minutes of it (STFPM)
FIXED_STEPS = ["efficientad_s", "dinomaly_b"]                       # training time does not depend on the size of the training set
EPOCHS = ["supersimplenet", "inp_former_b", "tinyglass", "efficientad_m"]
REFERENCE = ["adit_small", "adit_base", "procon", "rad"]             # large per-class banks with published Real-IAD numbers: cited, run there only if GPU time is left
GROUPS = {"reference": REFERENCE, "compact": COMPACT, "fixed": FIXED_STEPS, "epochs": EPOCHS}
BLIND = [m for m in COMPACT if m != "patchcore_lite_official" and m not in REFERENCE]      # the variant that follows the paper's formula is the one compared; the released code's variant stays on dev data
QUICK = ["ours_s2_64k", "patchcore_lite_paper", "adit_small"]
LOCK = ROOT / "PROTOCOL_LOCK.json"


def suite(ds, methods, classes=None, seeds=(0,), frame="full", flags=()):
    cmd = [sys.executable, "-m", "harness.suite", "--dataset", ds, "--frame", frame, "--methods", *methods, "--seeds", *map(str, seeds)]
    if classes:
        cmd += ["--classes", *classes]
    subprocess.run([*cmd, *(["--", *flags] if flags else [])], cwd=ROOT, check=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=["quick", "smoke", "repro", "dev", "ablation", "lock", "realiad", "realiad_c1", "status"])
    a.add_argument("--methods", nargs="+", choices=list(METHODS))
    a.add_argument("--classes", nargs="+")
    a.add_argument("--part", type=int, choices=[1, 2, 3], help="one person's share of the classes, see parts.py")
    a.add_argument("--seeds", nargs="+", type=int, default=[0])
    a.add_argument("--group", choices=list(GROUPS), default="compact", help="compact = no or very short training; fixed = training length independent of the data size; epochs = length grows with it")
    a.add_argument("--keep-images", action="store_true", help="Real-IAD: do not delete a class after it is finished")
    a = a.parse_args()
    cs = lambda ds: a.classes or share(a.part, ds)  # noqa: E731
    if a.stage in ("quick", "smoke"):
        suite("mvtec_ad", a.methods or (QUICK if a.stage == "quick" else [m for m in METHODS if m != "tinyglass_released_ckpt"]), a.classes or ["bottle"], flags=["--smoke"])
        for f in sorted((RUNS / "mvtec_ad" / "full").glob("*/*_smoke.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            if r.get("est_full_train_min"):
                print(f"{r['method']:16} full training on {r['cls']} ({r['n_train']} images) would take about {r['est_full_train_min']:.0f} min on {r['gpu']}")
    elif a.stage == "repro":
        suite("mvtec_ad", a.methods or ["patchcore_lite_official", "patchcore_lite_paper", "patchcore_edge", "padim_lite", "padim_edge", "tinyglass_released_ckpt",
                                        "procon", "adit_base", "rad"], a.classes, frame="native")
    elif a.stage == "dev":
        for ds in ("mvtec_ad", "visa"):
            suite(ds, a.methods or GROUPS[a.group], cs(ds), a.seeds)
    elif a.stage == "ablation":
        for ds in ("mvtec_ad", "visa"):
            subprocess.run([sys.executable, "-W", "ignore", "-m", "harness.ablate", "--dataset", ds, "--classes", *cs(ds)], cwd=ROOT, check=True)
    elif a.stage == "lock":
        assert not LOCK.exists(), f"already locked: {LOCK}"
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "sha256": code_hashes()}, indent=1), encoding="utf-8")
        print("locked ->", LOCK)
    elif a.stage in ("realiad", "realiad_c1"):
        assert LOCK.exists(), "Real-IAD is the blind test: run the `lock` stage first"
        now, old = code_hashes(), json.loads(LOCK.read_text(encoding="utf-8"))["sha256"]
        changed = [k for k in {*now, *old} if now.get(k) != old.get(k)]
        assert not changed, f"code or protocol changed after the lock: {changed}. Document the reason in PROTOCOL.md before making a new lock."
        ms = a.methods or (BLIND if a.group == "compact" else GROUPS[a.group])
        for c in cs(a.stage):
            if all(finished(RUNS / a.stage / "full" / m / f"{c}_s{s}.json") for m in ms for s in a.seeds):
                print(c, "finished")
                continue
            subprocess.run([sys.executable, "scripts/prepare_realiad.py", "--classes", c, "--views", "all" if a.stage == "realiad" else "c1"], cwd=ROOT, check=True)
            suite(a.stage, ms, [c], a.seeds)
            if not a.keep_images:
                shutil.rmtree(REALIAD / "realiad_1024" / c)
    else:
        for ds in CLASSES:
            todo = cs(ds) if not a.classes or ds == "mvtec_ad" else []
            for frame in ("full", "native"):
                for m in METHODS:
                    n = [finished(f) for c in todo for f in (RUNS / ds / frame / m).glob(f"{c}_s[0-9].json")]
                    if n:
                        print(f"{ds:11} {frame:6} {m:24} {sum(n):3}/{len(todo)} classes done, {len(n) - sum(n)} failed")


if __name__ == "__main__":
    main()
