"""The numbers recomputed from data/ must equal the numbers published in the original reports.

Expected values are copied from the original repository (README, STAGE8_PAPER_CLOSURE_REPORT.md,
MVTec AD 2 server snapshots) at commit 83e9a29.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TABLES = REPO / "results" / "tables"


def _rows(name: str) -> list[dict]:
    with open(TABLES / f"{name}.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _dev(method: str, budget: str, col: str, scales: str = "392+784", source: str | None = None) -> float:
    for r in _rows("dev27_all_methods"):
        if (r["method"], r["budget"], r["scales"]) == (method, budget, scales) and (source is None or r["source"] == source):
            return float(r[col])
    raise KeyError((method, budget, scales))


@pytest.mark.parametrize("method,budget,col,expected", [
    ("Comp-LDCT-GPTQ4", "64k", "aupro5", 83.27),        # Table 8, flagship INT4 @ 64 KiB
    ("Comp-LDCT-GPTQ4", "64k", "pixel_ap", 56.41),
    ("Comp-LDCT-GPTQ4", "64k", "image_auroc", 97.44),
    ("Comp-LDCT-GPTQ4", "16k", "aupro5", 76.71),
    ("Comp-LDCT-RTN4", "16k", "aupro5", 70.25),
    ("Comp-LDCT-RTN4", "64k", "aupro5", 82.67),
    ("RP-PCA-Tight-FP16", "64k", "aupro5", 82.52),
    ("RP-PCA-Tight-FP16", "64k", "kib", 63.47),
    ("RP-PCA-FP16", "64k", "aupro5", 80.79),
    ("Coreset-PQ16-1NN", "64k", "aupro5", 66.17),
    ("Coreset-INT8-1NN", "64k", "aupro5", 60.62),
    ("PCA-FP16", "full", "aupro5", 84.07),
    ("PCA-FP16", "full", "kib", 1700.85),
    ("Comp-INT8", "full", "kib", 307.78),
])
def test_dev27_headlines(method, budget, col, expected):
    assert round(_dev(method, budget, col), 2) == expected


def test_comp_int8_beats_pca_int8_under_budgets_stage1():
    rows = {(r["method_a"], r["budget_a"], r["method_b"]): r for r in _rows("hypotheses_stage1")}
    for budget, a, b, delta in (("256k", "83.93", "83.11", "0.836"), ("128k", "83.35", "81.36", "2.014"),
                                ("64k", "81.59", "77.75", "3.889")):
        r = rows[("Comp-INT8", budget, "PCA-INT8")]
        assert (r["aupro5_a"], r["aupro5_b"], r["verdict"]) == (a, b, "WIN")
        assert r["delta_pp"].startswith(delta)
    h1 = rows[("Comp-INT8", "full", "PCA-FP16")]
    assert (h1["aupro5_a"], h1["aupro5_b"], h1["verdict"]) == ("84.06", "84.07", "EQUIV")


def test_external_and_server_headlines():
    ext = {(r["dataset"], r["subset"], r["method"], r["scales"], r["budget"]): r for r in _rows("external_all")}
    assert round(float(ext[("kolektorsdd2", "all", "Comp-LDCT-GPTQ4", "392+784", "64k")]["aupro5"]), 2) == 94.62
    assert round(float(ext[("mpdd", "all", "Comp-LDCT-GPTQ4", "392+784", "64k")]["aupro5"]), 2) == 87.47
    assert round(float(ext[("mpdd", "all", "RP-PCA-Tight-FP16", "392+784", "64k")]["aupro5"]), 2) == 84.17
    srv = {(r["method"], r["split"]): r for r in _rows("ad2_private_server")}
    assert srv[("Comp-INT8", "test_private")]["aupro5"] == "56.08"
    assert srv[("Comp-LDCT-GPTQ4", "test_private")]["aupro5"] == "54.55"
    assert srv[("Comp-LDCT-GPTQ4", "test_private_mixed")]["aupro5"] == "45.83"


def test_multi_sku_and_latency_headlines():
    sku = {r["n_skus"]: r for r in _rows("multi_sku_footprint")}["5000"]
    ours, ref = float(sku["Comp-LDCT-GPTQ4 @ 64 KiB"]), float(sku["PCA-FP16 @ full rank"])
    assert f"{ours:.2f}" == "436.93" and f"{ref / ours:.2f}" == "19.29"
    lat = {(r["device"], r["method"], r["budget"]): r for r in _rows("latency_profile")}
    cpu = lat[("cpu", "Comp-LDCT-GPTQ4", "64k")]
    assert round(float(cpu["load_p50_ms"]), 2) == 5.73 and round(float(cpu["score_p50_ms"]), 2) == 5.12


def test_round2_headlines():
    """Numbers published in STAGE2_CHECKPOINT_REPORT.md, STAGE8_PAPER_CLOSURE_REPORT.md and STAGE9_DPLO_REPORT.md."""
    hf = {(r["blocks"], r["variant"]): r for r in _rows("head_free_pipeline")}
    assert round(float(hf[("5-8", "")]["aupro5"]), 2) == 83.66
    ctx = hf[("5-8", "+ spatial calibration (alpha 0) + K-means context head")]
    assert round(float(ctx["aupro5"]), 2) == 84.30 and round(float(ctx["kib"]), 1) == 288.8
    assert round(float(hf[("5-9", "")]["aupro5"]), 2) == 84.52
    ceil = {r["budget"]: r for r in _rows("stage9_ceiling")}
    assert [round(float(ceil[b]["headroom_pp"]), 3) for b in ("16k", "32k", "64k", "128k")] == [-0.254, 0.184, 0.145, 0.097]
    assert [round(float(ceil[b]["comp_ldct_gptq4"]), 2) for b in ("16k", "32k", "64k", "128k")] == [76.80, 81.24, 83.21, 83.82]
    pilot = {(r["method"], r["variant"], r["budget"]): r for r in _rows("stage9_pilot")}
    assert [round(float(pilot[("Comp-LDCT-ProjGPTQ4", "", b)]["aupro5"]), 2) for b in ("16k", "32k", "64k")] == [74.74, 81.43, 83.40]
    assert [round(float(pilot[("Comp-FP32", "", b)]["aupro5"]), 2) for b in ("16k", "32k", "64k")] == [73.98, 81.43, 83.62]
    ff = {(r["method"], r["budget"]): r for r in _rows("mvtec_fullframe")}
    assert round(float(ff[("Comp-LDCT-GPTQ4", "64k")]["aupro5_full_frame"]), 2) == 83.40
    assert round(float(ff[("PCA-FP16", "full")]["aupro5_full_frame"]), 2) == 83.50
    hp = [r for r in _rows("hyperparameter_sensitivity") if r["method"] == "Comp-LDCT-GPTQ4" and r["budget"] == "64k"]
    default = {r["parameter"]: r["aupro5"] for r in hp if r["default"] == "True"}
    assert set(default.values()) == {_rows_dev_s2_64()}  # every sweep's default equals the Table 8 bank
    leak = _rows("postqr_leakage_m3")
    assert sum(int(r["bound_holds"]) for r in leak) == sum(int(r["cases"]) for r in leak)


def _rows_dev_s2_64() -> str:
    return f"{_dev('Comp-LDCT-GPTQ4', '64k', 'aupro5'):.3f}"


def test_holdout_headlines():
    h = {(r["dataset"], r["subset"], r["method"], r["budget"]): r for r in _rows("blind_holdouts")}
    assert round(float(h[("mpdd", "all", "Comp-INT8", "256k")]["aupro5"]), 2) == 88.07
    assert round(float(h[("mpdd", "all", "PCA-INT8", "256k")]["aupro5"]), 2) == 82.49
    assert round(float(h[("mvtec_ad2", "all", "Comp-INT8", "256k")]["aupro5"]), 2) == 42.50
    assert round(float(h[("mvtec_ad2", "all", "PCA-INT8", "256k")]["aupro5"]), 2) == 45.03
