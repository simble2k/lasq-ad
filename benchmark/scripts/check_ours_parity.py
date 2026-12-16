"""Does the harness reproduce the team's stored full-frame numbers when it is given the same 80 % build split?"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import paths  # noqa: E402
from harness.adapters.ours import OursBPlus, OursS2  # noqa: E402
from harness.data import load_masks, load_split  # noqa: E402
from harness.evaluate import evaluate  # noqa: E402

K = [("aupro_05", "aupro_05_pct"), ("aupro_30", "aupro_30_pct"), ("pixel_ap", "pixel_ap_pct"), ("pixel_auroc", "pixel_auroc_pct"), ("image_auroc", "image_auroc_pct")]
ref = list(csv.DictReader(open(paths.TEAM / "sc203_bplus/results/stage8_paper_closure/session4_mvtec_ff_viz_profile/mvtec_fullframe_results.csv")))
for cls in sys.argv[1:]:
    man = json.loads((ROOT.parent / f"sc203_v3_v4_experiments/manifests/mvtec_ad/{cls}.json").read_text())
    build = {Path(r["path"]).name for r in man["records"] if r["split"] == "build"}
    sp = load_split("mvtec_ad", cls)
    tr = [p for p in sp.train if p.name in build]
    assert len(tr) == len(build)
    for M, arm, b in [(OursS2, "S2_gptq_int4", "64k"), (OursBPlus, "Bplus_int8", "256k")]:
        m = M()
        m.fit(tr)
        s, mp = m.predict(list(sp.test))
        e = evaluate(sp.labels, load_masks(sp, 256), s, mp)
        r = next(x for x in ref if x["category"] == cls and x["arm"] == arm and x["budget"] == b)
        print(cls, arm, f"{len(tr)}/{len(sp.train)} images", " ".join(f"{a}={100 * e[a]:.2f}/{float(r[c]):.2f}" for a, c in K), "(harness/stored)", flush=True)
