"""Zip everything this person produced (numbers only, no images): python scripts/pack_results.py OUT.zip"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.paths import RUNS  # noqa: E402

base, n = RUNS.parent, 0
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for d in ("runs", "ablation"):
        for f in sorted((base / d).rglob("*")):
            if f.suffix in (".json", ".npz"):
                z.write(f, f.relative_to(base).as_posix())
                n += 1
print(n, "files ->", sys.argv[1])
