"""Merge the four extra Real-IAD zips (ketqua_them{1..4}.zip, 2026-12-15) into results/merged.
python scripts/merge_extra.py ketqua_them1.zip ketqua_them2.zip ketqua_them3.zip ketqua_them4.zip
Adds runs/realiad/full/<method>/<cls>_s{1,2}.{json,npz} next to the seed-0 runs and extra/realiad/<cls>.json.
A file found in two zips must be byte-identical (a later part may carry an earlier part restored from Input)."""
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.data import CLASSES  # noqa: E402

CODE, ADDON = "dbe3cac3c36a", "c957c61c542909338bc3687cae4072088bf656d9d3524d7b7cb6932aa9e87e88"
SEEDED = ["padim_edge", "padim_lite", "patchcore_edge", "patchcore_lite_paper", "patchcore_wrn50_1pct", "stfpm_mbv2_official"]
ARMS = ["ours_s2_64k", "pca_fp16_top_full", "pca_ldct_gptq4_64k", "rp_pca_tight_fp16_64k", "coreset_pq16_64k",
        "local_subspace_b_s0", "local_subspace_b_s1", "local_subspace_b_s2"]
out = ROOT / "results" / "merged"
write, owner = {}, {}
for z in sys.argv[1:]:
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            p = Path(n).parts
            if n.endswith("/"):
                continue
            ok = (len(p) == 5 and p[:3] == ("runs", "realiad", "full") and p[3] in SEEDED and Path(n).suffix in (".json", ".npz")
                  and Path(n).stem.rsplit("_", 1)[-1] in ("s1", "s2")) or (len(p) == 3 and p[:2] == ("extra", "realiad") and n.endswith(".json"))
            if not ok or ".." in p:
                sys.exit(f"{z}: unexpected entry {n}")
            b = f.read(n)
            if n in write and write[n] != b:
                sys.exit(f"{n} differs between {owner[n]} and {z}")
            write[n], owner[n] = b, owner.get(n, z)
problems = []
for c in CLASSES["realiad"]:
    e = write.get(f"extra/realiad/{c}.json")
    if e is None:
        problems.append(f"extra missing {c}")
    else:
        r = json.load(io.BytesIO(e))
        if r["code_id"] != CODE or r["addon_sha256"] != ADDON or sorted(r["arms"]) != sorted(ARMS):
            problems.append(f"extra {c}: wrong code/addon/arms")
        s0 = json.loads((out / "runs/realiad/full/ours_s2_64k" / f"{c}_s0.json").read_text(encoding="utf-8"))["metrics"]["aupro_05"]
        if abs(r["arms"]["ours_s2_64k"]["metrics"]["aupro_05"] - s0) > 1e-4:   # 0.01 pp; GPU reductions are not bit-exact
            problems.append(f"extra {c}: S2 parity {r['arms']['ours_s2_64k']['metrics']['aupro_05']} vs {s0}")
    for m in SEEDED:
        for s in (1, 2):
            for ext in ("json", "npz"):
                n = f"runs/realiad/full/{m}/{c}_s{s}.{ext}"
                if n not in write:
                    problems.append(f"missing {n}")
                elif ext == "json":
                    r = json.load(io.BytesIO(write[n]))
                    if r["status"] != "ok" or r["code_id"] != CODE or r["seed"] != s or r["cls"] != c:
                        problems.append(f"bad {n}")
if problems:
    sys.exit("NOT MERGED:\n- " + "\n- ".join(problems[:40]))
for n, b in write.items():
    p = out / n
    if p.exists() and p.read_bytes() != b:
        sys.exit(f"{p} already exists with other content")
for n, b in write.items():
    p = out / n
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)
print("merged", len(write), "files ->", out)
