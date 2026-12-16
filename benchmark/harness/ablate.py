"""Ablation of the team's model on the DEVELOPMENT datasets only. Features are extracted once per class and shared by all arms.
python -m harness.ablate --dataset mvtec_ad --classes bottle        -> results/ablation/<dataset>/<cls>.json"""
from . import paths  # isort: skip

import argparse
import json

import torch

from .adapters.ours import OursS2
from .base import DEV
from .data import CLASSES, load_masks, load_split
from .evaluate import evaluate

K = 1024
# name: (what it tests, encoder kwargs or codec config, scales used)
S2 = dict(side_mode="adaptive", transform="left_dct", solver="gptq")
ARMS = {
    "main_s2_64k": ("reference", {**S2, "budget_bytes": 64 * K}, (0, 1)),
    "no_gptq": ("A: plain rounding instead of GPTQ", {**S2, "solver": "rtn", "budget_bytes": 64 * K}, (0, 1)),
    "no_rotation": ("B: no DCT rotation, GPTQ kept", {**S2, "transform": "raw", "budget_bytes": 64 * K}, (0, 1)),
    "no_rotation_no_gptq": ("A+B: raw INT4", {**S2, "transform": "raw", "solver": "rtn", "budget_bytes": 64 * K}, (0, 1)),
    "side_top": ("C: always store the top subspace", {**S2, "side_mode": "top", "budget_bytes": 64 * K}, (0, 1)),
    "side_minor": ("C: always store the minor subspace", {**S2, "side_mode": "minor", "budget_bytes": 64 * K}, (0, 1)),
    "scale_392_only": ("D: one scale, same total budget", {**S2, "budget_bytes": 64 * K}, (0,)),
    "scale_784_only": ("D: one scale, same total budget", {**S2, "budget_bytes": 64 * K}, (1,)),
    "budget_16k": ("E: budget", {**S2, "budget_bytes": 16 * K}, (0, 1)),
    "budget_32k": ("E: budget", {**S2, "budget_bytes": 32 * K}, (0, 1)),
    "budget_128k": ("E: budget", {**S2, "budget_bytes": 128 * K}, (0, 1)),
    "budget_full": ("E: no budget limit", {**S2, "budget_bytes": None}, (0, 1)),
    "upper_fp16_top_full": ("F: uncompressed detector", {"codec": "fp16", "side_mode": "top", "budget_bytes": None}, (0, 1)),
    "int8_adaptive_256k": ("F: B+ codec", {"codec": "int8", "side_mode": "adaptive", "budget_bytes": 256 * K}, (0, 1)),
}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", required=True, choices=["mvtec_ad", "visa"])      # Real-IAD is deliberately impossible here
    a.add_argument("--classes", nargs="*")
    a = a.parse_args()
    from sc203_bplus.runners.stage7_v3_optim import compute_build_cov_f64
    from sc203_bplus.runners.stage8_paper_closure import encode_stage8_subspace_bank
    from sc203_bplus.subspace_codec import SubspaceCodecConfig, encode_class_bank, fit_pca_spectrum, load_class_bank, score_multiscale_bank
    m = OursS2()
    for c in a.classes or CLASSES[a.dataset]:
        out = paths.RUNS.parent / "ablation" / a.dataset / f"{c}.json"
        try:
            if set(json.loads(out.read_text(encoding="utf-8"))["arms"]) == set(ARMS):
                print("exists", c)
                continue
        except (OSError, ValueError, KeyError):
            pass
        sp = load_split(a.dataset, c)
        tr, d1 = m._tokens(sp.train)
        spec = [fit_pca_spectrum(t, device=DEV) for t in tr]
        cov = [compute_build_cov_f64(t, device=DEV)[1] for t in tr]
        del tr
        d1()
        te, d2 = m._tokens(sp.test)
        gt = load_masks(sp, 256)
        res = {}
        for name, (why, kw, sc) in ARMS.items():
            w = (0.4, 0.6) if len(sc) == 2 else (1.0,)
            s, v = [spec[i] for i in sc], [cov[i] for i in sc]
            if "codec" in kw:
                enc = encode_class_bank(s, SubspaceCodecConfig(**kw))
            else:
                enc = encode_stage8_subspace_bank(s, v, scale_weights=w, **kw)
            x, mp = score_multiscale_bank([te[i] for i in sc], load_class_bank(enc["payload"], DEV), DEV)
            e = evaluate(sp.labels, gt, torch.as_tensor(x).float().cpu().numpy(), torch.as_tensor(mp).float().cpu().reshape(-1, *mp.shape[-2:]))
            res[name] = {"tests": why, "bytes": len(enc["payload"]), "metrics": e}
            print(f"{c:12} {name:22} {len(enc['payload']) / K:8.1f} KiB  AUPRO@5 {100 * e['aupro_05']:.2f}  P-AP {100 * e['pixel_ap']:.2f}  I-AUROC {100 * e['image_auroc']:.2f}", flush=True)
        del te
        d2()
        out.parent.mkdir(parents=True, exist_ok=True)
        t = out.with_suffix(".tmp")
        t.write_text(json.dumps({"dataset": a.dataset, "cls": c, "split_sha256": sp.digest(), "arms": res}, indent=1), encoding="utf-8")
        t.replace(out)


if __name__ == "__main__":
    main()
