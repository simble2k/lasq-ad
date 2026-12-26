"""Create the parity fixtures by running the ORIGINAL SC203 code (one-off, maintainer tool).

    python tools/make_golden.py --source <path to a checkout of sc203-subspace-compression @ 83e9a29>

For every method in ``lasq_ad.bank.RECIPES`` (plus the -noQR control) and several
byte budgets it encodes synthetic banks with the original functions
(``subspace_codec.encode_class_bank`` and ``stage8_mechanisms.encode_stage8_subspace_bank``),
decodes them with the original ``load_class_bank`` and scores synthetic test
images with the original ``score_multiscale_bank``. It writes

  tests/fixtures/golden.json  SHA-256 of every payload, decoded basis and anomaly map,
                              exact image scores, and the platform fingerprint
  tests/fixtures/golden.npz   for the small d=64 case: the original spectra, covariances,
                              test tokens and payloads (lets CI on another OS check
                              decoding exactly and encoding up to BLAS rounding)

The new package (``lasq_ad``) is NOT imported here except for the shared recipe
table and the deterministic synthetic data generator.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lasq_ad.bank import RECIPES  # noqa: E402  (recipe table only)
from lasq_ad.synthetic import make_maps, make_tokens  # noqa: E402

CONFIGS = {
    # name: (dim, n_build_images, budgets in KiB (None = full rank))
    "d64": (64, 60, [None, 2.0, 1.0]),
    "d768": (768, 4, [None, 64.0, 16.0]),
}
GRIDS = (4, 8)
N_TEST = 6


def fingerprint() -> dict:
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def _h(t: torch.Tensor | np.ndarray | bytes) -> str:
    if isinstance(t, bytes):
        return sha256(t).hexdigest()
    a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else t
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path, help="root of the original repository")
    args = ap.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from sc203_bplus import subspace_codec as sc  # original code
    from sc203_bplus import stage8_mechanisms as s8
    from sc203_bplus.runners import stage7_v3_optim as s7

    out_dir = REPO / "tests" / "fixtures"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc: dict = {"source": "sc203_bplus @ 83e9a29", "fingerprint": fingerprint(), "cases": {}, "spectra": {}}
    arrays: dict[str, np.ndarray] = {}
    cpu = torch.device("cpu")

    for cname, (dim, n_build, budgets) in CONFIGS.items():
        # d768 needs more tokens than dimensions for a full-rank covariance
        n_build_imgs = n_build if dim <= 64 else 50
        build = make_tokens(dim, n_images=n_build_imgs, grids=GRIDS, seed=1)
        test = make_tokens(dim, n_images=N_TEST, grids=GRIDS, seed=2, anomaly_strength=3.0)
        spectra = [sc.fit_pca_spectrum(t) for t in build]
        covs = [s7.compute_build_cov_f64(t)[1] for t in build]
        doc["spectra"][cname] = [
            {"k_top": sp.k_top, "evals": _h(sp.evals), "evecs": _h(sp.evecs), "mu": _h(sp.mu), "cov": _h(c)}
            for sp, c in zip(spectra, covs)
        ]
        if cname == "d64":
            for i, (sp, c, t) in enumerate(zip(spectra, covs, test)):
                arrays[f"d64_s{i}_mu"] = sp.mu.numpy()
                arrays[f"d64_s{i}_evals"] = sp.evals.numpy()
                arrays[f"d64_s{i}_evecs"] = sp.evecs.numpy()
                arrays[f"d64_s{i}_meta"] = np.array([sp.k_top, sp.dim, sp.n_tokens], dtype=np.int64)
                arrays[f"d64_s{i}_cov"] = c.numpy()
                arrays[f"d64_s{i}_test"] = t.numpy()

        for method, (kind, kwargs) in RECIPES.items():
            if method.startswith("Adapt-"):
                continue  # identical recipes to Comp-*; checked by the naming tests
            variants = [(method, True)] + ([(method + "-noQR", False)] if method == "Comp-INT8" else [])
            for label, use_qr in variants:
                for kib in budgets:
                    bb = None if kib is None else int(round(kib * 1024))
                    if kind == "class":
                        enc = sc.encode_class_bank(spectra, sc.SubspaceCodecConfig(budget_bytes=bb, use_qr=use_qr, **kwargs))
                    else:
                        enc = s8.encode_stage8_subspace_bank(spectra, covs, budget_bytes=bb, use_qr=use_qr, **kwargs)
                    loaded = sc.load_class_bank(enc["payload"], cpu, true_bases=enc["true_bases"])
                    scores, maps = sc.score_multiscale_bank(test, loaded, cpu)
                    key = f"{cname}|{label}|{'full' if kib is None else f'{kib:g}KiB'}"
                    doc["cases"][key] = {
                        "payload_sha256": enc["payload_sha256"],
                        "raw_bytes": enc["raw_bytes"],
                        "cols_per_scale": enc["cols_per_scale"],
                        "sides_per_scale": enc["sides_per_scale"],
                        "Q_sha256": [_h(h["Q"]) for h in loaded["heads"]],
                        "maps_sha256": _h(maps),
                        "scores": [float(x) for x in scores.tolist()],
                        "sin_theta_max": [d["sin_theta_max"] for d in loaded["diagnostics"]],
                    }
                    if cname == "d64":
                        arrays[f"payload|{key}"] = np.frombuffer(enc["payload"], dtype=np.uint8)

        # Stage 7 cross-check: the locked Stage 7 encoder gives the same bytes for S2 / C0 / B0.
        for arm, method in (("S2", "Comp-LDCT-GPTQ4"), ("C0", "Comp-DCT2D-RTN4"), ("B0", "Comp-INT8")):
            for kib in budgets:
                bb = None if kib is None else int(round(kib * 1024))
                e7 = s7.encode_stage7_bank(spectra, covs, arm, bb)
                key = f"{cname}|{method}|{'full' if kib is None else f'{kib:g}KiB'}"
                doc["cases"][key][f"stage7_{arm}_payload_equal"] = e7["payload_sha256"] == doc["cases"][key]["payload_sha256"]

    # Metrics: original evaluate_predictions / exact_aupro_reference / paired_image_bootstrap on synthetic maps.
    from sc203_bplus import metrics as mt

    doc["metrics"] = {"evaluate": {}, "exact_aupro_05": {}}
    boot_items = []
    for seed in (0, 1):
        d = make_maps(seed=seed)
        for k, v in d.items():
            arrays[f"metrics_s{seed}_{k}"] = v
        for which in ("a", "b"):
            maps = d[f"maps_{which}"]
            scores = maps.reshape(len(maps), -1).max(axis=1)
            res = mt.evaluate_predictions(d["labels"], d["masks"], scores, maps, cpu)
            doc["metrics"]["evaluate"][f"s{seed}_{which}"] = {k: (None if v is None else float(v)) for k, v in res.items()}
            loc = d["labels"] == 1
            doc["metrics"]["exact_aupro_05"][f"s{seed}_{which}"] = float(
                mt.exact_aupro_reference(d["masks"][loc], maps[loc], fpr_cap=0.05))
        boot_items.append({"category": f"c{seed}", "masks": d["masks"], "labels": d["labels"],
                           "maps_a": d["maps_a"], "maps_b": d["maps_b"]})
    boot = mt.paired_image_bootstrap(boot_items, n_resamples=200, seed=0)
    doc["metrics"]["bootstrap"] = json.loads(json.dumps(boot, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))

    (out_dir / "golden.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    np.savez_compressed(out_dir / "golden.npz", **arrays)
    n_eq7 = sum(v for c in doc["cases"].values() for k, v in c.items() if k.startswith("stage7_"))
    print(f"wrote {len(doc['cases'])} cases; Stage 7 byte-equal checks passed: {n_eq7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
