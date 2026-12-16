"""Run ONE method on ONE class:
python -m harness.run --method ours_s2_64k --dataset mvtec_ad --cls bottle [--frame native] [--smoke]"""
from . import paths  # isort: skip  (sets cache directories before torch / huggingface_hub are imported)

import argparse
import json
import os
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .data import CLASSES, load_masks, load_split
from .registry import METHODS, get
from .version import code_id


def finished(out: Path) -> bool:
    """A cut-off session can leave a damaged file behind: that counts as not finished."""
    try:
        return json.loads(out.read_text(encoding="utf-8"))["status"] != "error"
    except (OSError, ValueError, KeyError):
        return False


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--method", required=True, choices=list(METHODS))
    a.add_argument("--dataset", required=True, choices=list(CLASSES))
    a.add_argument("--cls", required=True)
    a.add_argument("--data-root", default=None)
    a.add_argument("--frame", default="full", choices=["full", "native"],
                   help="full = whole image for every method (main table); native = the paper's own crop (reproduction check)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--smoke", action="store_true", help="a few training steps only: checks the pipeline; accuracy of trained methods is meaningless")
    a.add_argument("--save-maps", action="store_true")
    a.add_argument("--force", action="store_true", help="re-run even if a successful result exists")
    a.add_argument("--out", default=str(paths.RUNS))
    a = a.parse_args()
    out = (Path(a.out) / a.dataset / a.frame / a.method / f"{a.cls}_s{a.seed}{'_smoke' if a.smoke else ''}.json").resolve()
    if not a.force and finished(out):
        print("exists:", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    sp = load_split(a.dataset, a.cls, a.data_root)
    K = get(a.method)
    rec = {"method": a.method, "dataset": a.dataset, "cls": a.cls, "frame": a.frame, "seed": a.seed, "split_sha256": sp.digest(),
           "n_train": len(sp.train), "n_test": len(sp.test), "n_test_anom": int(sp.labels.sum()), "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0), "code_id": code_id(), "part": os.environ.get("BENCH_PART"), "os": platform.platform()}
    try:
        torch.cuda.set_per_process_memory_fraction(0.95)      # Windows would otherwise spill into system RAM silently and crawl
        torch.cuda.reset_peak_memory_stats()
        m = K(frame=a.frame, smoke=a.smoke, dataset=a.dataset, cls=a.cls)
        t = time.perf_counter()
        m.fit(list(sp.train), seed=a.seed)
        torch.cuda.synchronize()
        rec["fit_s"] = time.perf_counter() - t
        rec["fit_peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        s, maps = m.predict(list(sp.test))
        torch.cuda.synchronize()
        rec["predict_s_per_image_incl_io"] = (time.perf_counter() - t) / len(sp.test)
        rec["predict_peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        # A test image must get the same score and map no matter which other images are predicted with it.
        probe = [0, len(sp.test) // 2, len(sp.test) - 1]
        diff = []
        for i in probe:
            s1, m1 = m.predict([sp.test[i]])
            diff += [abs(float(s1[0]) - float(s[i])) / (abs(float(s[i])) + 1e-12), float((m1[0] - maps[i]).abs().max() / (maps[i].abs().max() + 1e-12))]
        rec["batch_dependence_max_rel_diff"] = max(diff)
        assert len(s) == len(maps) == len(sp.test) and np.isfinite(s).all()
        rec.update(tier=m.tier, crop=m.crop, deviations=list(m.deviations), trained_steps=getattr(m, "global_step", None), est_full_train_min=getattr(m, "est_full_train_min", None), memory=m.memory())
        del m
        torch.cuda.empty_cache()
        from .evaluate import evaluate
        rec["metrics"] = evaluate(sp.labels, load_masks(sp, 256, rec["crop"]), s, maps)
        rec["status"] = "smoke" if a.smoke and K.needs_training else "ok"
        extra = {"maps": maps.half().numpy()} if a.save_maps else {}
        np.savez_compressed(out.with_suffix(".npz"), scores=s, labels=sp.labels, images=[p.relative_to(sp.root).as_posix() for p in sp.test], **extra)
    except Exception as e:  # noqa: BLE001  (recorded in the result file, never silently dropped)
        rec.update(status="error", error=repr(e)[:800], traceback=traceback.format_exc()[-3000:])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    tmp.replace(out)                                             # never a half-written result
    g = rec.get("metrics", {})
    keys = ("image_auroc", "pixel_auroc", "pixel_ap", "aupro_05", "aupro_30")
    print(f"[{rec['status']}] {a.method} {a.dataset}/{a.cls} {a.frame}", {k: round(100 * g[k], 2) for k in keys if k in g},
          f"batchdep {rec.get('batch_dependence_max_rel_diff', -1):.1e}, class {rec.get('memory', {}).get('class_bytes', 0) / 1024:.1f} KiB, fit {rec.get('fit_s', 0):.0f}s, vram {rec.get('predict_peak_vram_mb', 0):.0f} MB",
          rec.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
