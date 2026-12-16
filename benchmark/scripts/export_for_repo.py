"""Write the merged results as plain CSV + metadata for the team repository (data/sota_lowmem/).
python scripts/export_for_repo.py <repo>/data/sota_lowmem"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.version import code_id  # noqa: E402

M, OUT = ROOT / "results" / "merged", Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
K = ["image_auroc", "image_ap", "image_f1max", "pixel_auroc", "pixel_ap", "pixel_f1max", "aupro_30", "aupro_05"]
rows, gpus, parts = [], Counter(), Counter()
seeds = []
for f in sorted((M / "runs").glob("*/full/*/*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    assert r["status"] == "ok" and r["code_id"] == "dbe3cac3c36a" and f.stem.endswith(f"_s{r['seed']}"), f
    if r["seed"] != 0:                      # extra seeds 1-2 (Real-IAD, 2026-12-15), kept apart from the frozen seed-0 table
        seeds.append({"dataset": r["dataset"], "category": r["cls"], "method_id": r["method"], "seed": r["seed"], "gpu": r["gpu"],
                      **{f"{k}_pct": f"{100 * r['metrics'][k]:.4f}" for k in K}})
        continue
    gpus[r["gpu"]] += 1
    parts[r.get("part") or "stfpm add-on"] += 1
    rows.append({"dataset": r["dataset"], "category": r["cls"], "method_id": r["method"], "tier": r["tier"], "seed": r["seed"], "gpu": r["gpu"],
                 "run_part": r.get("part") or "stfpm_addon", **{f"{k}_pct": f"{100 * r['metrics'][k]:.4f}" for k in K},
                 "shared_bytes": r["memory"]["shared_bytes"], "class_bytes": r["memory"]["class_bytes"]})
rows.sort(key=lambda x: (x["dataset"], x["method_id"], x["category"]))
with open(OUT / "sota_lowmem_per_class.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
seeds.sort(key=lambda x: (x["dataset"], x["method_id"], x["category"], x["seed"]))
with open(OUT / "sota_lowmem_seeds_per_class.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, list(seeds[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(seeds)
extra, addon = [], set()
for f in sorted((M / "extra").glob("*/*.json")):
    a = json.loads(f.read_text(encoding="utf-8"))
    assert a["code_id"] == "dbe3cac3c36a", f
    addon.add(a["addon_sha256"])
    for n, x in a["arms"].items():
        extra.append({"dataset": a["dataset"], "category": a["cls"], "config": n, "bytes": x["bytes"],
                      **{f"{k}_pct": f"{100 * x['metrics'][k]:.4f}" for k in K}})
with open(OUT / "sota_lowmem_realiad_extra_per_class.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, list(extra[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(extra)
abl = []
for f in sorted((M / "ablation").glob("*/*.json")):
    a = json.loads(f.read_text(encoding="utf-8"))
    for n, x in a["arms"].items():
        abl.append({"dataset": a["dataset"], "category": a["cls"], "config": n, "question": x["tests"], "bytes": x["bytes"],
                    **{f"{k}_pct": f"{100 * x['metrics'][k]:.4f}" for k in ("aupro_05", "aupro_30", "pixel_ap", "pixel_auroc", "image_auroc")}})
with open(OUT / "sota_lowmem_ablation_per_class.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, list(abl[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(abl)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
meta = {"harness_code_id": code_id(), "protocol_sha256": sha(ROOT / "PROTOCOL.md"), "stfpm_addon_sha256": sha(ROOT / "addons" / "stfpm_official.py"),
        "result_zips_sha256": {p.name: sha(p) for p in sorted((ROOT / "results" / "from_kaggle").glob("*.zip"))},
        "extra_zips_sha256": {p.name: sha(p) for p in sorted((ROOT / "results" / "from_kaggle" / "extra").glob("*.zip"))},
        "realiad_extra_addon_sha256": sorted(addon), "realiad_extra_addon_file_sha256": sha(ROOT / "addons" / "realiad_extra.py"),
        "runs": len(rows), "seed_runs": len(seeds), "realiad_extra_rows": len(extra), "ablation_rows": len(abl), "gpu_runs": dict(gpus), "runs_by_part": dict(parts),
        "protocol": "one model per class, Real-IAD all 5 views, full frame, 256x256 scoring, seed 0; methods list frozen 2026-12-12 before any Real-IAD result",
        "stfpm_note": "stfpm_mbv2_official replaces stfpm_mbv2 (wrong weight decay, last epoch); corrected after part-1 Real-IAD results were seen, settings taken from the official code"}
(OUT / "sota_lowmem_run_metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
print(len(rows), len(seeds), len(extra), len(abl), meta["gpu_runs"])
