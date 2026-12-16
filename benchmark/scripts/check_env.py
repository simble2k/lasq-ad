"""After `pipeline quick`: does this machine reproduce the reference numbers on MVTec AD / bottle? Stops with an error if not."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.paths import RUNS  # noqa: E402

REF = {"ours_s2_64k": (82.29, 0.5), "patchcore_lite_paper": (64.57, 1.0), "adit_small": (88.03, 0.5)}     # AUPRO@0.05 measured on a Colab T4, tolerance in points
bad = 0
for m in REF:
    f = RUNS / "mvtec_ad" / "full" / m / "bottle_s0_smoke.json"
    r = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"status": "missing"}
    if m not in REF:
        ok, msg = r["status"] == "smoke", f"status {r['status']} {r.get('error', '')[:150]}"
    elif r["status"] != "ok":
        ok, msg = False, f"status {r['status']} {r.get('error', '')[:150]}"
    else:
        x = 100 * r["metrics"]["aupro_05"]
        ok, msg = abs(x - REF[m][0]) <= REF[m][1], f"AUPRO@5 {x:.2f}, reference {REF[m][0]} +/- {REF[m][1]}"
    bad += not ok
    print("OK  " if ok else "SAI ", f"{m:22}", msg)
print("\nMOI TRUONG DUNG, chay tiep duoc" if not bad else "\nCO LOI: dung lai, gui man hinh nay cho truong nhom")
sys.exit(bad > 0)
