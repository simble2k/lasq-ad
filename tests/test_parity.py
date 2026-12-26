"""The extracted package must reproduce the original SC203 code.

Fixtures were produced by ``tools/make_golden.py`` running the ORIGINAL code
(sc203_bplus @ 83e9a29). Two levels of checking:

* strict   - same platform fingerprint as the fixture (OS, torch, numpy):
             every payload, decoded basis and anomaly map must be byte-identical.
* portable - any platform: decoding the original payloads must give the original
             image scores, and re-encoding from the original spectra must give the
             same sizes / columns and (almost) the same INT codes. Different BLAS
             libraries may flip a rounding decision in rare coefficients.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import pytest
import torch

from lasq_ad.bank import RECIPES, encode_bank, load_bank
from lasq_ad.pca import PCASpectrum, compute_build_cov_f64, fit_pca_spectrum
from lasq_ad.scoring import score_images
from lasq_ad.synthetic import make_tokens

FIX = Path(__file__).parent / "fixtures"
GOLDEN = json.loads((FIX / "golden.json").read_text(encoding="utf-8"))
ARR = np.load(FIX / "golden.npz")
CONFIGS = {"d64": (64, 60), "d768": (768, 50)}
GRIDS = (4, 8)


def _same_platform() -> bool:
    fp = GOLDEN["fingerprint"]
    return (
        fp["system"] == platform.system()
        and fp["machine"] == platform.machine()
        and fp["torch"] == torch.__version__
        and fp["numpy"] == np.__version__
    )


def _h(t) -> str:
    a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else t
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _cases():
    for key in sorted(GOLDEN["cases"]):
        cname, label, budget = key.split("|")
        yield pytest.param(cname, label, budget, id=key)


def _split(label: str) -> tuple[str, bool]:
    return (label[:-5], False) if label.endswith("-noQR") else (label, True)


def _kib(budget: str) -> float | None:
    return None if budget == "full" else float(budget[:-3])


_DATA_CACHE: dict[str, tuple] = {}


def _data(cname: str):
    if cname not in _DATA_CACHE:
        dim, n_build = CONFIGS[cname]
        build = make_tokens(dim, n_images=n_build, grids=GRIDS, seed=1)
        test = make_tokens(dim, n_images=6, grids=GRIDS, seed=2, anomaly_strength=3.0)
        spectra = [fit_pca_spectrum(t) for t in build]
        covs = [compute_build_cov_f64(t)[1] for t in build]
        _DATA_CACHE[cname] = (spectra, covs, test)
    return _DATA_CACHE[cname]


def _golden_d64_inputs():
    spectra, covs, test = [], [], []
    for i in range(len(GRIDS)):
        k_top, dim, n_tok = (int(v) for v in ARR[f"d64_s{i}_meta"])
        spectra.append(PCASpectrum(
            mu=torch.from_numpy(ARR[f"d64_s{i}_mu"]), evals=torch.from_numpy(ARR[f"d64_s{i}_evals"]),
            evecs=torch.from_numpy(ARR[f"d64_s{i}_evecs"]), k_top=k_top, dim=dim, n_tokens=n_tok,
            ev_threshold=0.99,
        ))
        covs.append(torch.from_numpy(ARR[f"d64_s{i}_cov"]))
        test.append(torch.from_numpy(ARR[f"d64_s{i}_test"]))
    return spectra, covs, test


def test_every_encoder_recipe_has_fixtures():
    labels = {k.split("|")[1] for k in GOLDEN["cases"]}
    expected = {m for m in RECIPES if not m.startswith("Adapt-")} | {"Comp-INT8-noQR"}
    assert labels == expected


def test_stage7_and_stage8_encoders_agree_in_original_code():
    flags = [v for c in GOLDEN["cases"].values() for k, v in c.items() if k.startswith("stage7_")]
    assert len(flags) == 18 and all(flags)


@pytest.mark.skipif(not _same_platform(), reason="strict byte parity needs the fixture's OS/torch/numpy")
@pytest.mark.parametrize("cname,label,budget", list(_cases()))
def test_strict_byte_parity(cname, label, budget):
    spectra, covs, test = _data(cname)
    ref_sp = GOLDEN["spectra"][cname]
    for sp, c, ref in zip(spectra, covs, ref_sp):
        assert (sp.k_top, _h(sp.evecs), _h(sp.evals), _h(sp.mu), _h(c)) == (
            ref["k_top"], ref["evecs"], ref["evals"], ref["mu"], ref["cov"])
    method, use_qr = _split(label)
    enc = encode_bank(spectra, method, budget_kib=_kib(budget), covs=covs, use_qr=use_qr)
    gold = GOLDEN["cases"][f"{cname}|{label}|{budget}"]
    assert enc["payload_sha256"] == gold["payload_sha256"]
    loaded = load_bank(enc["payload"])
    assert [_h(h["Q"]) for h in loaded["heads"]] == gold["Q_sha256"]
    scores, maps = score_images(test, loaded)
    assert _h(maps) == gold["maps_sha256"]
    assert [float(x) for x in scores.tolist()] == gold["scores"]


@pytest.mark.parametrize("cname,label,budget", [p for p in _cases() if p.values[0] == "d64"])
def test_portable_decode_and_reencode(cname, label, budget):
    spectra, covs, test = _golden_d64_inputs()
    key = f"{cname}|{label}|{budget}"
    gold = GOLDEN["cases"][key]
    payload = ARR[f"payload|{key}"].tobytes()
    assert sha256(payload).hexdigest() == gold["payload_sha256"]

    # 1) decoding + scoring the ORIGINAL payload reproduces the original scores
    scores, _ = score_images(test, load_bank(payload))
    np.testing.assert_allclose(scores.numpy(), np.array(gold["scores"], dtype=np.float32), rtol=1e-4, atol=1e-5)

    # 2) re-encoding from the ORIGINAL spectra gives the same layout and nearly identical codes
    method, use_qr = _split(label)
    enc = encode_bank(spectra, method, budget_kib=_kib(budget), covs=covs, use_qr=use_qr)
    assert enc["raw_bytes"] == gold["raw_bytes"]
    assert enc["cols_per_scale"] == gold["cols_per_scale"]
    assert enc["sides_per_scale"] == gold["sides_per_scale"]
    a = np.frombuffer(enc["payload"], dtype=np.uint8)
    b = np.frombuffer(payload, dtype=np.uint8)
    assert (a != b).mean() <= 0.01
