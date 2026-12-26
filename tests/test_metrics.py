"""Metrics (AUPRO, pixel AP, paired bootstrap): parity with the original code + ported unit tests."""

from __future__ import annotations

import json
from pathlib import Path
import platform

import numpy as np
import pytest
import torch

from lasq_ad.metrics import (
    ExtendedLocalization,
    _fast_aupro_curve_per_image,
    _integrate_pro_batch,
    evaluate_predictions,
    exact_aupro_reference,
    paired_image_bootstrap,
)

FIX = Path(__file__).parent / "fixtures"
GOLDEN = json.loads((FIX / "golden.json").read_text(encoding="utf-8"))
ARR = np.load(FIX / "golden.npz")
CPU = torch.device("cpu")
SAME_PLATFORM = (
    GOLDEN["fingerprint"]["system"] == platform.system()
    and GOLDEN["fingerprint"]["torch"] == torch.__version__
    and GOLDEN["fingerprint"]["numpy"] == np.__version__
)


def _close(a, b):
    if a is None or b is None:
        assert a is b
    elif SAME_PLATFORM:
        assert a == b
    else:
        assert a == pytest.approx(b, rel=1e-6, abs=1e-9)


def _inputs(seed: int) -> dict[str, np.ndarray]:
    return {k: ARR[f"metrics_s{seed}_{k}"] for k in ("masks", "labels", "maps_a", "maps_b")}


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("which", ["a", "b"])
def test_evaluate_predictions_matches_original(seed, which):
    d = _inputs(seed)
    maps = d[f"maps_{which}"]
    res = evaluate_predictions(d["labels"], d["masks"], maps.reshape(len(maps), -1).max(axis=1), maps, CPU)
    gold = GOLDEN["metrics"]["evaluate"][f"s{seed}_{which}"]
    assert set(res) == set(gold)
    for k, v in gold.items():
        _close(None if res[k] is None else float(res[k]), v)
    loc = d["labels"] == 1
    _close(exact_aupro_reference(d["masks"][loc], maps[loc], fpr_cap=0.05),
           GOLDEN["metrics"]["exact_aupro_05"][f"s{seed}_{which}"])


def test_paired_bootstrap_matches_original():
    items = []
    for seed in (0, 1):
        d = _inputs(seed)
        items.append({"category": f"c{seed}", **d})
    boot = paired_image_bootstrap(items, n_resamples=200, seed=0)
    gold = GOLDEN["metrics"]["bootstrap"]
    for k in ("macro_delta_mean_pp", "macro_ci95_low_pp", "macro_ci95_high_pp"):
        _close(float(boot[k]), gold[k])
    np.testing.assert_allclose(np.asarray(boot["macro_samples_pp"]), np.asarray(gold["macro_samples_pp"]),
                               rtol=0 if SAME_PLATFORM else 1e-6)


# ---- ported from sc203_bplus/tests/test_sc203_bplus.py


def test_small_region_filter_never_divides_by_zero_and_identical_maps_give_zero_delta():
    masks = np.zeros((10, 32, 32), dtype=bool)
    for i in range(8):
        masks[i, 5 + i, 5] = True
    masks[8, 10:13, 10:13] = True
    masks[9, 15:20, 15:20] = True
    rng = np.random.default_rng(0)
    maps = rng.random((10, 32, 32)).astype(np.float32)
    maps[masks] += 1.5
    labels = np.ones(10, dtype=np.int64)
    labels[0] = 0
    masks[0] = False
    for min_area in (0, 4, 16, 100):
        res = evaluate_predictions(labels, masks, maps.max(axis=(1, 2)), maps, CPU, min_small_area=min_area)
        assert np.isfinite(res["aupro_05"])
        if min_area == 4:
            assert res["small_regions"] >= 1 and res["small_aupro_05"] is not None
        if min_area == 100:
            assert res["small_regions"] == 0 and res["small_aupro_05"] is None
    boot = paired_image_bootstrap([{"category": "c", "masks": masks, "maps_a": maps, "maps_b": maps}],
                                  n_resamples=500, seed=42)
    assert abs(boot["macro_delta_mean_pp"]) < 1e-9
    assert abs(boot["macro_ci95_low_pp"]) < 1e-9 and abs(boot["macro_ci95_high_pp"]) < 1e-9


def test_fast_bootstrap_aupro_matches_exact_reference_with_ties_and_skewed_resamples():
    rng = np.random.default_rng(1234)
    n_imgs, h, w = 16, 24, 24
    masks = np.zeros((n_imgs, h, w), dtype=bool)
    maps = rng.normal(0.0, 1.0, size=(n_imgs, h, w)).astype(np.float32)
    maps[:4] += 2.5
    for i in range(4, n_imgs):
        masks[i, 8:12, 8:12] = True
        maps[i, 8:12, 8:12] += 2.2
    maps = np.round(maps * 20.0) / 20.0
    ref_full = exact_aupro_reference(masks, maps, fpr_cap=0.05)
    ev_full = ExtendedLocalization(masks).on_device(CPU).evaluate_device(torch.as_tensor(maps))["aupro_05"]
    assert abs(ref_full - ev_full) < 1e-4
    bg_c, bg_t, reg_o, reg_c = _fast_aupro_curve_per_image(masks, maps, fpr_cap=0.05, n_bins=512)
    fast_full = float(_integrate_pro_batch(bg_c, bg_t, reg_o, reg_c, np.ones((1, n_imgs)), fpr_cap=0.05)[0])
    assert abs(fast_full - ref_full) < 1.5e-3
    w_skew = np.array([[0, 0, 0, 0, 3, 2, 1, 2, 0, 3, 1, 1, 2, 0, 1, 0]], dtype=np.float64)
    fast_skew = float(_integrate_pro_batch(bg_c, bg_t, reg_o, reg_c, w_skew, fpr_cap=0.05)[0])
    rep_idx = np.repeat(np.arange(n_imgs), w_skew[0].astype(int))
    assert abs(fast_skew - exact_aupro_reference(masks[rep_idx], maps[rep_idx], fpr_cap=0.05)) < 2.0e-3


def test_class_level_inference_matches_stage8_json_and_holm():
    import csv
    from lasq_ad import holm_bonferroni_adjust, stratified_class_level_inference

    repo = Path(__file__).resolve().parents[1]
    table = list(csv.DictReader((repo / "data/dev27/stage8_table8_dev27.csv").open(encoding="utf-8", newline="")))
    by_key = {(r["dataset"], r["category"], r["arm"], r["budget"]): float(r["aupro_05_pct"]) for r in table}
    gold = json.loads((repo / "data/dev27/stage8_dev27_class_stats.json").read_text(encoding="utf-8"))[0]
    deltas: dict[str, dict[str, float]] = {"mvtec_ad": {}, "visa": {}}
    for ds, cat, arm, bud in sorted(by_key):
        if arm == gold["arm_a"] and bud == gold["budget_a"] and (ds, cat, gold["arm_b"], gold["budget_b"]) in by_key:
            deltas[ds][cat] = by_key[(ds, cat, arm, bud)] - by_key[(ds, cat, gold["arm_b"], gold["budget_b"])]
    res = stratified_class_level_inference(deltas, stratum_weights={"mvtec_ad": 0.5, "visa": 0.5}, seed=20308)
    for k in ("obs_weighted_mean_pp", "bca_ci95_low_pp", "bca_ci95_high_pp", "signflip_p_two_sided"):
        assert res[k] == pytest.approx(gold[k], rel=1e-12, abs=1e-12)
    assert (res["wins_gt_margin"], res["ties_within_margin"], res["losses_lt_neg_margin"]) == (
        gold["wins_gt_margin"], gold["ties_within_margin"], gold["losses_lt_neg_margin"]
    )
    adj = holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": pytest.approx(0.03), "c": pytest.approx(0.06), "b": pytest.approx(0.06)}
