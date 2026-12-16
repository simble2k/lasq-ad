"""Add-on (outside harness/, so the code id stays dbe3cac3c36a): extra arms on ONE class that all use the DINOv2-B tokens of our model,
extracted once and shared.
  ours_s2_64k             parity check: must equal the harness result of ours_s2_64k on the same class
  pca_fp16_top_full       uncompressed detector, same backbone (how much does compression cost on this dataset?)
  pca_ldct_gptq4_64k      same INT4 codec on the PCA side instead of the complement
  rp_pca_tight_fp16_64k   random-projection PCA, FP16, packed to the same cap (Stage 8c rule)
  coreset_pq16_64k        greedy k-center coreset + product quantisation (K=16), 1-NN by ADC
  local_subspace_b_s{0,1,2}  LocalSubspaceAD-B with seeds 0, 1, 2 (s0 is a parity check against the harness run)
Settings of the baselines are the team's Stage 8 / 8c code, called as is (sc203_bplus); only the seed is fixed (20308) instead of
20308 + class index, because Real-IAD has no Stage 8 class order.
python addons/realiad_extra.py --dataset realiad --cls audiojack [--out results/extra]   -> <out>/<dataset>/<cls>.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import paths  # noqa: E402,I001  (cache dirs before torch)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from harness.adapters.ours import OursS2  # noqa: E402
from harness.base import DEV, module_bytes  # noqa: E402
from harness.data import CLASSES, load_masks, load_split  # noqa: E402
from harness.evaluate import evaluate  # noqa: E402
from harness.local_subspace import fit_local, model_bytes, score_local  # noqa: E402
from harness.version import code_id  # noqa: E402

K = 1024
SEED = 20308
LOCAL_SEEDS = (0, 1, 2)
ARMS = ["ours_s2_64k", "pca_fp16_top_full", "pca_ldct_gptq4_64k", "rp_pca_tight_fp16_64k", "coreset_pq16_64k",
        *[f"local_subspace_b_s{s}" for s in LOCAL_SEEDS]]
SHA = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", required=True, choices=list(CLASSES))
    a.add_argument("--cls", required=True)
    a.add_argument("--out", default=str(paths.RUNS.parent / "extra"))
    a.add_argument("--chunk", type=int, default=256, help="test images per feature pass; a multiple of 8 keeps the fp16 batches of the harness")
    a = a.parse_args()
    out = Path(a.out) / a.dataset / f"{a.cls}.json"
    try:
        if set(json.loads(out.read_text(encoding="utf-8"))["arms"]) == set(ARMS):
            print("exists", out)
            return
    except (OSError, ValueError, KeyError):
        pass

    from sc203_bplus.runners.stage7_v3_optim import S2_GAMMA, compute_build_cov_f64
    from sc203_bplus.runners.stage8_paper_closure import _prepare_shared_coreset_tokens, encode_stage8_subspace_bank
    from sc203_bplus.runners.stage8c_patch import encode_rp_pca_bank_tight
    from sc203_bplus.stage8_baselines import (encode_coreset_pq_bank, load_coreset_pq_bank, load_rp_pca_bank, score_coreset_pq_bank,
                                              score_rp_pca_bank)
    from sc203_bplus.subspace_codec import (SubspaceCodecConfig, encode_class_bank, fit_pca_spectrum, gaussian_blur_separable, load_class_bank,
                                            mtop1p_score, score_multiscale_bank)

    t_all = time.perf_counter()
    sp = load_split(a.dataset, a.cls)
    m = OursS2()
    tm: dict[str, float] = {}

    t = time.perf_counter()
    tr, done_tr = m._tokens(sp.train)
    tm["extract_train"] = time.perf_counter() - t
    tr_t = [x if torch.is_tensor(x) else torch.from_numpy(x) for x in tr]                     # zero-copy views of the disk-backed memmaps
    t = time.perf_counter()
    spec = [fit_pca_spectrum(x, device=DEV) for x in tr]
    covp = [compute_build_cov_f64(x, device=DEV) for x in tr]
    tm["pca"] = time.perf_counter() - t
    banks, info = {}, {}

    def keep(name, payload, loader, **extra):
        banks[name] = loader(payload, DEV)
        info[name] = {"bytes": len(payload), **extra}

    t = time.perf_counter()
    keep("ours_s2_64k", encode_stage8_subspace_bank(spec, [c[1] for c in covp], budget_bytes=64 * K, solver="gptq")["payload"], load_class_bank)
    keep("pca_fp16_top_full", encode_class_bank(spec, SubspaceCodecConfig(side_mode="top", codec="fp16", budget_bytes=None))["payload"], load_class_bank)
    e = encode_stage8_subspace_bank(spec, [c[1] for c in covp], budget_bytes=64 * K, side_mode="top", transform="left_dct", solver="gptq",
                                    hessian_mode="full", gamma=S2_GAMMA)
    keep("pca_ldct_gptq4_64k", e["payload"], load_class_bank, feasible=bool(e["feasible"]))
    tm["encode_subspace"] = time.perf_counter() - t
    t = time.perf_counter()
    e = encode_rp_pca_bank_tight(tr_t, budget_bytes=64 * K, device=DEV, seed=SEED, precomputed_covs=covp)
    keep("rp_pca_tight_fp16_64k", e["payload"], load_rp_pca_bank, feasible=bool(e["feasible"]), d_rp=[int(x) for x in e["d_rp_per_scale"]])
    tm["encode_rp_pca"] = time.perf_counter() - t
    t = time.perf_counter()
    ordb, pmeta = _prepare_shared_coreset_tokens(tr_t, max_select=7500, device=DEV, seed=SEED)
    e = encode_coreset_pq_bank(ordb, budget_bytes=64 * K, m_sub=32, k_centroids=16, device=DEV, seed=SEED, pool_meta=pmeta)
    keep("coreset_pq16_64k", e["payload"], load_coreset_pq_bank, feasible=bool(e["feasible"]), vectors=[int(x) for x in e["counts_per_scale"]])
    del ordb
    tm["encode_coreset_pq"] = time.perf_counter() - t
    local = {}
    for s in LOCAL_SEEDS:
        t = time.perf_counter()
        local[s] = fit_local(np.asarray(tr[1]), 128, seed=s)
        tm[f"fit_local_s{s}"] = time.perf_counter() - t
        info[f"local_subspace_b_s{s}"] = {"bytes": model_bytes(local[s], 2.0), "clusters": len(local[s]["ranks"])}
    del tr, tr_t
    done_tr()

    scores = {k: [] for k in ARMS}
    maps = {k: [] for k in ARMS}
    t = time.perf_counter()
    for i in range(0, len(sp.test), a.chunk):
        te, done_te = m._tokens(sp.test[i:i + a.chunk])
        te_t = [x if torch.is_tensor(x) else torch.from_numpy(x) for x in te]
        for k in ("ours_s2_64k", "pca_fp16_top_full", "pca_ldct_gptq4_64k"):
            sc, mp = score_multiscale_bank(te, banks[k], DEV)
            scores[k].append(torch.as_tensor(sc).float().cpu())
            maps[k].append(torch.as_tensor(mp).float().cpu().reshape(-1, *mp.shape[-2:]).half())
        for k, fn in (("rp_pca_tight_fp16_64k", score_rp_pca_bank), ("coreset_pq16_64k", score_coreset_pq_bank)):
            sc, mp = fn(te_t, banks[k], DEV)
            scores[k].append(sc.float().cpu())
            maps[k].append(mp.float().cpu().half())
        for s in LOCAL_SEEDS:                                     # same steps as harness LocalSubspace.predict
            r = score_local(np.asarray(te[1]), local[s])
            r = F.interpolate(r[:, None], (224, 224), mode="bilinear", align_corners=False)
            r = gaussian_blur_separable(r).reshape(-1, 224, 224)
            scores[f"local_subspace_b_s{s}"].append(mtop1p_score(r).float().cpu())
            maps[f"local_subspace_b_s{s}"].append(r.float().cpu().half())
        del te, te_t
        done_te()
        print(f"  scored {min(i + a.chunk, len(sp.test))}/{len(sp.test)}", flush=True)
    tm["score_all_arms"] = time.perf_counter() - t

    gt = load_masks(sp, 256)
    res = {}
    for k in ARMS:
        s = torch.cat(scores[k]).numpy()
        mp = torch.cat(maps[k]).float()
        assert len(s) == len(mp) == len(sp.test) and np.isfinite(s).all(), k
        res[k] = {**info[k], "metrics": evaluate(sp.labels, gt, s, mp)}
        maps[k] = scores[k] = None
        g = res[k]["metrics"]
        print(f"{a.cls:16} {k:24} {res[k]['bytes'] / K:9.1f} KiB  AUPRO@5 {100 * g['aupro_05']:.2f}  P-AP {100 * g['pixel_ap']:.2f}  "
              f"I-AUROC {100 * g['image_auroc']:.2f}", flush=True)
    tm["total"] = time.perf_counter() - t_all
    rec = {"dataset": a.dataset, "cls": a.cls, "split_sha256": sp.digest(), "n_train": len(sp.train), "n_test": len(sp.test), "code_id": code_id(),
           "addon_sha256": SHA, "seed": SEED, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "times_s": tm,
           "shared_bytes": module_bytes(m._enc()), "arms": res}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(f"[ok] extra {a.dataset}/{a.cls} {tm['total'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
