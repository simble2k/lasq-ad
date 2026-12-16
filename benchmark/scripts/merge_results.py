"""Merge the result zips of the three people and check that they belong together.
python scripts/merge_results.py results_phan1.zip results_phan2.zip results_phan3.zip   -> results/merged/{runs,ablation}
Then: set BENCH_RUNS to results/merged/runs and use harness.report / harness.compare."""
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.data import CLASSES  # noqa: E402

out = ROOT / "results" / "merged"
owner, code, gpu, split, anchor, done, errors = {}, defaultdict(set), defaultdict(set), defaultdict(set), {}, defaultdict(set), []
write = {}
for k, z in enumerate(sys.argv[1:], 1):
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            parts = Path(n).parts
            if parts[0] not in ("runs", "ablation") or ".." in parts or Path(n).suffix not in (".json", ".npz"):
                sys.exit(f"{z}: unexpected entry {n}")
            if "/stfpm_mbv2/" in n:            # wrong training settings; replaced by stfpm_mbv2_official (addons/, its own result zip)
                continue
            b = f.read(n)
            if n.endswith(".json"):
                r = json.load(io.BytesIO(b))
                if parts[0] == "runs":
                    if n.endswith("_smoke.json"):
                        if r["method"] == "ours_s2_64k" and r["status"] == "ok":
                            anchor[k] = round(100 * r["metrics"]["aupro_05"], 2)
                        continue
                    code[r.get("code_id")].add(k)
                    gpu[r["gpu"]].add(k)
                    split[r["dataset"], r["cls"]].add(r["split_sha256"])
                    if r["status"] == "ok":
                        done[r["dataset"], r["frame"], r["method"]].add(r["cls"])
                    else:
                        errors.append(f"person {k}: {r['method']} {r['dataset']}/{r['cls']}: {r.get('error', '')[:120]}")
            elif n.endswith("_smoke.npz"):
                continue
            if n in owner:
                sys.exit(f"{n} was produced by both {owner[n]} and {k}: somebody ran the wrong part")
            owner[n] = k
            write[n] = b
problems = []
if len(code) != 1:
    problems.append(f"different code versions: { {c: sorted(v) for c, v in code.items()} }")
if any(len(v) != 1 for v in split.values()):
    problems.append("different train/test splits: " + str([k for k, v in split.items() if len(v) != 1]))
if anchor and max(anchor.values()) - min(anchor.values()) > 1:
    problems.append(f"the shared check (S2 on bottle) differs by more than 1 point: {anchor}")
print("GPUs:", {g: sorted(v) for g, v in gpu.items()}, "| shared check S2/bottle AUPRO@5:", anchor)
for (ds, fr, m), c in sorted(done.items()):
    miss = sorted(set(CLASSES[ds]) - c)
    print(f"{ds:10} {fr:6} {m:24} {len(c)}/{len(CLASSES[ds])}", "" if not miss else f"missing {miss}")
print("\n".join(errors))
if problems:
    sys.exit("NOT MERGED:\n- " + "\n- ".join(problems))
if out.exists() and any(out.rglob("*.json")):
    sys.exit(f"{out} already has results, move it away first")
for n, b in write.items():
    p = out / n
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)
print("merged", len(write), "files ->", out)
