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


def test_dev27_64k_uses_stage8_mechanism_ci_not_stage7():
    md = (TABLES / "dev27_64k.md").read_text(encoding="utf-8")
    rtn_line = next(line for line in md.splitlines() if line.startswith("| Comp-LDCT-RTN4 |"))
    assert "[0.438, 0.758] INCONC" in rtn_line
    assert "[0.371, 0.744]" not in rtn_line

    contrasts = _rows("statistical_contrasts")
    s7_mech = [r for r in contrasts if r["source_contrast_id"].startswith("MECH_") and "_vs_C1" in r["source_contrast_id"]]
    assert len(s7_mech) == 6 and all(r["source"] == "Stage 7" for r in s7_mech)
    s8_mech = [r for r in contrasts if r["source"] == "Stage 8 mechanism"]
    assert len(s8_mech) == 5


def test_stage6_m3_allocation_contrasts_included():
    contrasts = [r for r in _rows("statistical_contrasts") if r["source_contrast_id"].startswith("EXPLORATORY_")]
    assert len(contrasts) == 4
    assert all(r["source"] == "Stage 6" and r["method_a"] == "Comp-DCT2D-RTN4" and r["method_b"] == "Comp-DCT2D-RTN4"
               for r in contrasts)


def test_kolektor_k3_confirmatory_verdicts():
    kol = [r for r in _rows("statistical_contrasts") if r["dataset"] == "kolektorsdd2"]
    prim = [r for r in kol if r["source"] == "Stage 8 (pre-locked, K=3)"]
    sec = [r for r in kol if r["source"] == "Stage 8 (pre-locked, secondary)"]
    assert len(prim) == 3 and len(sec) == 10
    assert all(r["ci_type"] == "Bonferroni k=3" and r["verdict"] == "WIN" for r in prim)
    assert all(r["ci_type"] == "95% bootstrap" for r in sec)


def test_per_class_csvs_have_no_duplicates():
    for path in sorted((REPO / "results" / "per_class").glob("*.csv")):
        with open(path, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert rows and "group" in rows[0]
        keys = [
            (r["dataset"], r["subset"] or "all", r["category"], r["method"], r["budget"],
             r["scales"], r["backbone"], r["blocks"], r["variant"])
            for r in rows
        ]
        assert len(keys) == len(set(keys)), f"duplicate keys in {path.name}"


def test_benchmark_100pct_extra_ablation_headlines():
    sens = {(r["parameter"], r["setting"]): r for r in _rows("benchmark_100pct_sensitivity")}
    assert len(sens) == 13
    assert all(r["n_mvtec"] == "15" and r["n_visa"] == "12" for r in sens.values())
    assert float(sens[("variance threshold tau", "0.995 (complement tail matches default tau=0.99)")]["aupro5"]) == pytest.approx(84.395, abs=0.01)
    assert float(sens[("load-time QR", "disabled (-noQR)")]["aupro5"]) == pytest.approx(84.389, abs=0.01)
    assert float(sens[("equal-budget INT8 control", "64 KiB (same cap as INT4)")]["aupro5"]) == pytest.approx(82.529, abs=0.01)

    bb = {(r["backbone"], r["method"], r["budget"]): r for r in _rows("benchmark_100pct_cross_backbone")}
    assert len(bb) == 12
    assert all(r["n_mvtec"] == "15" and r["n_visa"] == "12" for r in bb.values())
    assert float(bb[("DINOv2-S/14-reg4", "Comp-LDCT-GPTQ4", "64k")]["aupro5"]) == pytest.approx(82.63, abs=0.01)
    assert float(bb[("DINOv2-S/14-reg4", "Comp-LDCT-GPTQ4", "64k")]["kib"]) == pytest.approx(36.76, abs=0.01)
    assert float(bb[("CLIP ViT-B/16", "PCA-LDCT-GPTQ4", "64k")]["aupro5"]) == pytest.approx(66.09, abs=0.01)
    assert float(bb[("WideResNet-50", "PCA-LDCT-GPTQ4", "64k")]["aupro5"]) == pytest.approx(54.31, abs=0.01)
    assert float(bb[("WideResNet-50", "Comp-LDCT-GPTQ4", "64k")]["aupro5"]) == pytest.approx(52.77, abs=0.01)


def test_benchmark_100pct_kaggle_full_suite_headlines():
    res = {
        (r["method"], r["budget"], r["scales"], r["blocks"], r["variant"]): r
        for r in _rows("benchmark_100pct_results")
    }
    assert len(res) == 92
    assert all(r["n_mvtec"] == "15" and r["n_visa"] == "12" for r in res.values())
    assert round(float(res[("Comp-LDCT-GPTQ4", "64k", "392+784", "5-8", "")]["aupro5"]), 2) == 84.39
    assert round(float(res[("Comp-LDCT-GPTQ4", "full", "392+784", "5-8", "")]["aupro5"]), 2) == 85.13
    assert round(float(res[("PCA-FP16", "full", "392+784", "5-8", "")]["aupro5"]), 2) == 85.13
    assert round(float(res[("Comp-FP32", "64k", "392+784", "5-8", "")]["aupro5"]), 2) == 84.41
    assert round(float(res[("Comp-INT8", "64k", "392+784", "5-8", "")]["aupro5"]), 2) == 82.54
    assert round(float(res[("RP-PCA-Tight-FP16", "16k", "392+784", "5-8", "")]["aupro5"]), 2) == 79.78
    assert float(res[("RP-PCA-Tight-FP16", "32k", "392+784", "5-8", "")]["aupro5"]) == 82.505
    assert round(float(res[("RP-PCA-Tight-FP16", "64k", "392+784", "5-8", "")]["aupro5"]), 2) == 83.72
    assert round(float(res[("Comp-LDCT-GPTQ4", "64k", "392+784", "5-9", "")]["aupro5"]), 2) == 85.30
    assert round(float(res[("Comp-LDCT-GPTQ4", "64k", "392+518", "5-8", "")]["aupro5"]), 2) == 82.71
    assert round(float(res[("Comp-LDCT-RTN4", "32k", "392+784", "5-8", "")]["aupro5"]), 2) == 80.64
    assert round(float(res[("Comp-LDCT-RTN4", "128k", "392+784", "5-8", "")]["aupro5"]), 2) == 84.60
    assert round(float(res[("Comp-RTN4", "32k", "392+784", "5-8", "")]["aupro5"]), 2) == 62.82
    assert round(float(res[("Comp-RTN4", "128k", "392+784", "5-8", "")]["aupro5"]), 2) == 83.25

    m3_rows = [r for r in res.values() if r["m3_holds"]]
    assert len(m3_rows) == 54
    assert all(r["m3_holds"] == "27/27" for r in m3_rows)

    contrasts = _rows("benchmark_100pct_contrasts")
    assert len(contrasts) == 17
    by_b = {(r["method_a"], r["budget_a"], r["method_b"], r["budget_b"], r["scales_b"], r["blocks_b"]): r
            for r in contrasts}
    assert by_b[("Comp-LDCT-GPTQ4", "64k", "Comp-INT8", "64k", "392+784", "5-8")]["verdict"] == "WIN"
    assert by_b[("Comp-LDCT-GPTQ4", "64k", "Comp-FP32", "64k", "392+784", "5-8")]["verdict"] == "EQUIV"
    assert by_b[("Comp-LDCT-GPTQ4", "full", "PCA-FP16", "full", "392+784", "5-8")]["verdict"] == "EQUIV"
    assert by_b[("Comp-LDCT-GPTQ4", "64k", "RP-PCA-Tight-FP16", "64k", "392+784", "5-8")]["verdict"] == "INCONC"


def test_subspacead_g_and_realiad_followup_headlines():
    sg = {(r["benchmark"], r["arm"]): r for r in _rows("subspacead_g_compression")}
    assert round(float(sg[("realiad", "SubspaceAD-G-FP32")]["aupro5"]), 2) == 91.41
    assert round(float(sg[("realiad", "Comp-LDCT-GPTQ4_full")]["aupro5"]), 2) == 91.38
    assert round(float(sg[("realiad", "Comp-LDCT-GPTQ4_256k")]["aupro5"]), 2) == 91.27
    assert round(float(sg[("realiad", "Comp-LDCT-GPTQ4_64k")]["aupro5"]), 2) == 90.15
    assert round(float(sg[("dev27", "SubspaceAD-G-FP32")]["aupro5"]), 2) == 85.57
    assert round(float(sg[("dev27", "Comp-LDCT-GPTQ4_full")]["aupro5"]), 2) == 85.55
    assert round(float(sg[("dev27", "Comp-LDCT-GPTQ4_256k")]["aupro5"]), 2) == 85.43
    assert round(float(sg[("dev27", "Comp-LDCT-GPTQ4_64k")]["aupro5"]), 2) == 83.70

    sg_c = {(r["benchmark"], r["contrast"]): r for r in _rows("subspacead_g_contrasts")}
    assert sg_c[("realiad", "Comp-LDCT-GPTQ4_full_vs_FP32_ref")]["verdict"] == "EQUIV"
    assert sg_c[("realiad", "Comp-LDCT-GPTQ4_256k_vs_FP32_ref")]["verdict"] == "EQUIV"
    assert sg_c[("realiad", "Comp-LDCT-GPTQ4_256k_vs_Oracle_256k")]["verdict"] == "EQUIV"
    assert sg_c[("dev27", "Comp-LDCT-GPTQ4_full_vs_FP32_ref")]["verdict"] == "EQUIV"
    assert sg_c[("dev27", "Comp-LDCT-GPTQ4_256k_vs_FP32_ref")]["verdict"] == "EQUIV"
    assert sg_c[("dev27", "Comp-LDCT-GPTQ4_64k_vs_RTN4_64k")]["verdict"] == "WIN"
    # Unified rule requires Holm p < 0.05 for WIN/LOSS on both Dev-27 and Real-IAD
    assert sg_c[("dev27", "Comp-LDCT-GPTQ4_64k_vs_PCA-LDCT-GPTQ4_64k")]["verdict"] == "INCONC"
    assert sg_c[("dev27", "Comp-LDCT-GPTQ4_256k_vs_RTN4_256k")]["verdict"] == "INCONC"

    ex = {(r["table"], r["method"]): r for r in _rows("sota_lowmem_realiad_extra")}
    assert round(float(ex[("same_features", "Comp-LDCT-GPTQ4")]["aupro_05"]), 2) == 89.16
    assert round(float(ex[("same_features", "PCA-FP16 (full rank, not compressed)")]["aupro_05"]), 2) == 90.19
    assert ex[("seeds", "PatchCore-Edge")]["identical_seeds"] == "True"
    exc = {(r["table"], r["method"]): r for r in _rows("sota_lowmem_realiad_extra_contrasts")}
    assert exc[("same_features_aupro_05", "Coreset-PQ16 @ 64 KiB")]["verdict"] == "WIN"
    assert exc[("same_features_aupro_05", "PCA-FP16 (full rank, not compressed)")]["verdict"] == "LOSS"
    assert exc[("seeds", "LocalSubspaceAD-B (re-implemented) (3-seed mean)")]["verdict"] == "INCONC"

    lat = {r["method"]: r for r in _rows("latency_vram_same_gpu")}
    assert round(float(lat["Comp-LDCT-GPTQ4 @ 64 KiB (DINOv2-B, 392+784)"]["e2e_p50_ms"]), 2) == 61.79
    assert round(float(lat["Comp-LDCT-GPTQ4 @ 64 KiB (DINOv2-S, 392+784)"]["e2e_p50_ms"]), 2) == 29.96


def test_tier3_bits_rotations_realiad_gptq_and_tier4_systems_headlines():
    br = {(r["method"], r["budget"], r["variant"]): r for r in _rows("bits_rotations_dev27")}
    assert len(br) == 19
    assert round(float(br[("Comp-LDCT-GPTQ4", "64k", "")]["aupro5"]), 2) == 84.39
    assert round(float(br[("Comp-LDCT-GPTQ3", "64k", "")]["aupro5"]), 2) == 84.38
    assert round(float(br[("Comp-LDCT-RTN3", "64k", "")]["aupro5"]), 2) == 78.98
    assert round(float(br[("Comp-LDCT-GPTQ2", "64k", "")]["aupro5"]), 2) == 83.88
    assert round(float(br[("Comp-LDCT-RTN2", "64k", "")]["aupro5"]), 2) == 66.19
    assert round(float(br[("Comp-LDCT-GPTQ3", "16k", "")]["aupro5"]), 2) == 79.80
    assert round(float(br[("Comp-LDCT-GPTQ2", "16k", "")]["aupro5"]), 2) == 80.80
    assert round(float(br[("Comp-Had256-GPTQ4", "64k", "")]["aupro5"]), 2) == 84.38
    assert all(r["bound_holds_classes"] == "27/27" for r in br.values())
    brc = {r["contrast"]: r for r in _rows("bits_rotations_dev27_contrasts")}
    assert brc["lasq4_minus_b3_ldct_gptq_64k"]["verdict"] == "EQUIV"
    assert brc["lasq4_minus_rot_had256_gptq4_64k"]["verdict"] == "EQUIV"
    assert brc["lasq4_minus_rot_rand0_gptq4_64k"]["verdict"] == "EQUIV"

    rg = {(r["method"], r["budget"]): r for r in _rows("realiad_gptq4_vs_rtn4")}
    assert len(rg) == 6
    assert round(float(rg[("Comp-LDCT-GPTQ4", "64k")]["aupro_05"]), 2) == 89.15
    assert round(float(rg[("Comp-LDCT-RTN4", "64k")]["aupro_05"]), 2) == 88.76
    assert round(float(rg[("Comp-FP32", "64k")]["aupro_05"]), 2) == 89.24
    assert round(float(rg[("Comp-LDCT-GPTQ4", "16k")]["aupro_05"]), 2) == 81.90
    assert round(float(rg[("Comp-LDCT-RTN4", "16k")]["aupro_05"]), 2) == 73.89
    rgc = {r["contrast"]: r for r in _rows("realiad_gptq4_vs_rtn4_contrasts")}
    assert rgc["64k_gptq_minus_oracle"]["verdict"] == "EQUIV"
    assert rgc["64k_gptq_minus_rtn"]["verdict"] == "INCONC"
    assert rgc["16k_gptq_minus_rtn"]["verdict"] == "WIN"

    st = {r["method"]: r for r in _rows("systems_benchmark_t4")}
    assert round(float(st["Comp-LDCT-GPTQ4, 64 KiB (with QR)"]["switch_p50_ms"]), 2) == 2.76
    assert round(float(st["Comp-LDCT-GPTQ4-noQR, 64 KiB (no QR)"]["switch_p50_ms"]), 2) == 1.80
    assert round(float(st["RP-PCA-Tight-FP16, 64 KiB"]["switch_p50_ms"]), 2) == 55.25
    assert round(float(st["RP-PCA-Tight-FP16, 64 KiB"]["decoded_bank_vram_kib"]), 1) == 1842.2

    ob = {r["name"]: r for r in _rows("offline_build_t4")}
    assert round(float(ob["Comp-LDCT-GPTQ4 (eigendec. + DCT + GPTQ4)"]["wall_time_ms"]), 2) == 870.98
    assert round(float(ob["RP-PCA-Tight-FP16 (binary search + RP QR)"]["wall_time_ms"]), 2) == 2154.18


def test_tier5_gptq_optimality_and_cpu_multisku_headlines():
    opt = {r["arm_id"]: r for r in _rows("gptq_optimality_dev27")}
    assert len(opt) == 41
    assert round(float(opt["b4_gptq_64k"]["aupro5"]), 2) == 84.39
    assert round(float(opt["b4_gptq_16k"]["aupro5"]), 2) == 78.28
    assert round(float(opt["b4_rtn_mseclip_16k"]["aupro5"]), 2) == 73.16
    assert round(float(opt["b4_rtn_group64_16k"]["aupro5"]), 2) == 72.59
    assert round(float(opt["b4_gptq_cd10_16k"]["aupro5"]), 2) == 78.37
    assert round(float(opt["b4_gptq_projh_64k"]["aupro5"]), 2) == 84.41
    assert round(float(opt["oracle_fp32_strided_16k"]["aupro5"]), 2) == 81.43
    assert round(float(opt["b3_rtn_peak_16k"]["aupro5"]), 2) == 56.94
    assert round(float(opt["b2_rtn_peak_16k"]["aupro5"]), 2) == 46.44

    oc = {(r["family"], r["contrast"]): r for r in _rows("gptq_optimality_dev27_contrasts")}
    assert oc[("paired_strong_rtn_16k4", "gptq16k_minus_rtn_mseclip")]["verdict"] == "WIN"
    assert oc[("paired_strong_rtn_16k4", "gptq16k_minus_rtn_group64")]["verdict"] == "WIN"
    assert oc[("paired_strong_rtn_64k3", "gptq3b_minus_rtn_mseclip")]["verdict"] == "WIN"
    assert oc[("paired_cd_optimality", "cd10_minus_gptq_16k4")]["verdict"] == "EQUIV"
    assert oc[("paired_cd_optimality", "gptq_minus_rtncd10_64k2")]["verdict"] == "WIN"
    assert oc[("paired_projh_and_oracle", "fullh_minus_projh_64k")]["verdict"] == "EQUIV"
    assert oc[("paired_projh_and_oracle", "strided_minus_contig_or16k")]["verdict"] == "WIN"
    assert oc[("paired_projh_and_oracle", "gptq16k_minus_contig_or16k")]["verdict"] == "WIN"

    ln = {(int(r["train_n"]), r["variant"]): r for r in _rows("gptq_optimality_dev27_lown")}
    assert round(float(ln[(10, "Comp-LDCT-GPTQ4 (64 KiB)")]["aupro5_mean"]), 2) == 83.13
    assert round(float(ln[(10, "Comp-FP32 oracle (64 KiB cols)")]["aupro5_mean"]), 2) == 83.12

    cpu = {(r["component"], int(r["threads"]), r["method"]): r for r in _rows("systems_cpu_multisku")}
    assert round(float(cpu[("codec", 4, "Comp-LDCT-GPTQ4, 64 KiB (with QR)")]["switch_p50_ms"]), 2) == 9.59
    assert round(float(cpu[("codec", 4, "Comp-LDCT-GPTQ4, 64 KiB (with QR)")]["scoring_or_fwd_p50_ms"]), 2) == 7.55
    assert round(float(cpu[("backbone", 4, "DINOv2-B/14 (FP32, 392+784 px)")]["scoring_or_fwd_p50_ms"]), 1) == 4633.0
    assert round(float(cpu[("backbone", 4, "DINOv2-S/14 (FP32, 392+784 px)")]["scoring_or_fwd_p50_ms"]), 1) == 1673.9

    msku = {r["method"]: r for r in _rows("multisku_1000_scaling")}
    assert round(float(msku["Comp-LDCT-GPTQ4, 64 KiB (with QR)"]["total_serialized_mib"]), 2) == 62.47
    assert round(float(msku["Comp-LDCT-GPTQ4, 64 KiB (with QR)"]["gpu_switches_per_s"]), 1) == 218.0
    assert round(float(msku["RP-PCA-Tight-FP16, 64 KiB"]["gpu_switches_per_s"]), 1) == 18.3

    enc = {(r["budget"], r["method"]): r for r in _rows("offline_encode_cpu")}
    assert round(float(enc[("64kib", "Comp-LDCT-GPTQ4 (1-pass)")]["encode_p50_ms"]), 2) == 366.46
    assert round(float(enc[("64kib", "RP-PCA-Tight-FP16")]["encode_p50_ms"]), 2) == 2070.86


def test_tier5_realiad_followup_headlines():
    rf = {r["arm_id"]: r for r in _rows("realiad_followup")}
    assert len(rf) == 25
    # Track 1: DINOv2-S/14 (30 classes)
    assert round(float(rf["s14_pca_fp16"]["aupro_05"]), 2) == 87.99
    assert round(float(rf["s14_lasq_full"]["aupro_05"]), 2) == 87.86
    assert round(float(rf["s14_lasq_full"]["kib"]), 1) == 36.2
    assert round(float(rf["s14_pca_gptq4_64k"]["aupro_05"]), 2) == 87.18
    assert round(float(rf["s14_lasq_16k"]["aupro_05"]), 2) == 86.15
    assert round(float(rf["s14_rtn4_peak_16k"]["aupro_05"]), 2) == 85.29
    assert round(float(rf["s14_oracle_16k"]["aupro_05"]), 2) == 86.30
    # Track 2: DINOv2-B/14 (30 classes)
    assert round(float(rf["b14_b4_gptq_16k"]["aupro_05"]), 2) == 81.90
    assert round(float(rf["b14_b4_rtn_peak_16k"]["aupro_05"]), 2) == 73.89
    assert round(float(rf["b14_b4_rtn_mseclip_16k"]["aupro_05"]), 2) == 76.32
    assert round(float(rf["b14_b4_rtn_diagh_16k"]["aupro_05"]), 2) == 76.70
    assert round(float(rf["b14_b4_rtn_group64_16k"]["aupro_05"]), 2) == 76.16
    assert round(float(rf["b14_b3_gptq_16k"]["aupro_05"]), 2) == 84.03
    assert round(float(rf["b14_b3_rtn_peak_16k"]["aupro_05"]), 2) == 58.04
    assert round(float(rf["b14_b2_gptq_16k"]["aupro_05"]), 2) == 85.58
    assert round(float(rf["b14_b2_rtn_peak_16k"]["aupro_05"]), 2) == 51.87
    assert round(float(rf["b14_b4_gptq_64k"]["aupro_05"]), 2) == 89.15
    assert round(float(rf["b14_b4_rtn_mseclip_64k"]["aupro_05"]), 2) == 88.90
    assert round(float(rf["b14_b4_rtn_group64_64k"]["aupro_05"]), 2) == 88.90
    assert round(float(rf["b14_b3_gptq_64k"]["aupro_05"]), 2) == 89.34
    assert round(float(rf["b14_b3_rtn_peak_64k"]["aupro_05"]), 2) == 85.18
    assert round(float(rf["b14_b2_gptq_64k"]["aupro_05"]), 2) == 88.83
    assert round(float(rf["b14_b2_rtn_peak_64k"]["aupro_05"]), 2) == 75.22
    # Track 3: DINOv2-G/14 @ 64 KiB (30 classes)
    assert round(float(rf["vitg_b4_gptq_64k"]["aupro_05"]), 2) == 90.17
    assert round(float(rf["vitg_b4_rtn_peak_64k"]["aupro_05"]), 2) == 88.59
    assert round(float(rf["vitg_oracle_64k"]["aupro_05"]), 2) == 90.25

    # Break-even class counts
    be = {r["baseline"]: r for r in _rows("realiad_followup_breakeven")}
    assert int(be["STFPM-MNV2"]["s14_lasq_full_n"]) == 34
    assert int(be["PatchCore-Lite"]["s14_lasq_full_n"]) == 158
    assert int(be["PaDiM-Lite"]["s14_lasq_full_n"]) == 615
    assert be["PatchCore-Lite"]["s14_pca_fp16_n"] == ""
    assert int(be["STFPM-MNV2"]["b14_lasq_64k_ref_n"]) == 140

    # Paired contrasts
    rc = {(r["family"], r["contrast"]): r for r in _rows("realiad_followup_contrasts")}
    assert rc[("dinov2_s", "s14_lasq_full_minus_pca_fp16")]["verdict"] == "EQUIV"
    assert rc[("dinov2_s", "s14_lasq_16k_minus_rtn4_peak_16k")]["verdict"] == "WIN"
    assert rc[("dinov2_s", "s14_lasq_16k_minus_oracle_16k")]["verdict"] == "EQUIV"
    assert rc[("dinov2_b_16k", "b14_16k_gptq_minus_rtn_peak")]["verdict"] == "WIN"
    assert rc[("dinov2_b_16k", "b14_16k_gptq_minus_rtn_mseclip")]["verdict"] == "WIN"
    assert rc[("dinov2_b_16k", "b14_16k_gptq_minus_rtn_diagh")]["verdict"] == "WIN"
    assert rc[("dinov2_b_16k", "b14_16k_gptq_minus_rtn_group64")]["verdict"] == "WIN"
    assert rc[("dinov2_b_16k", "b14_16k_b3_gptq_minus_rtn_peak")]["verdict"] == "WIN"
    assert rc[("dinov2_b_16k", "b14_16k_b2_gptq_minus_rtn_peak")]["verdict"] == "WIN"
    assert rc[("dinov2_b_64k", "b14_64k_gptq_minus_rtn_mseclip")]["verdict"] == "EQUIV"
    assert rc[("dinov2_b_64k", "b14_64k_gptq_minus_rtn_group64")]["verdict"] == "EQUIV"
    assert rc[("dinov2_b_64k", "b14_64k_b3_gptq_minus_b4_gptq")]["verdict"] == "EQUIV"
    assert rc[("dinov2_b_64k", "b14_64k_b3_gptq_minus_rtn_peak")]["verdict"] == "WIN"
    assert rc[("dinov2_b_64k", "b14_64k_b2_gptq_minus_rtn_peak")]["verdict"] == "WIN"
    assert rc[("dinov2_b_64k", "b14_64k_b2_gptq_minus_b4_gptq")]["verdict"] == "INCONC"
    assert rc[("vitg_rtn64", "vitg_64k_gptq_minus_rtn_peak")]["verdict"] == "WIN"
    assert rc[("vitg_rtn64", "vitg_64k_gptq_minus_oracle")]["verdict"] == "EQUIV"
    assert rc[("vitg_rtn64", "vitg_64k_rtn_peak_minus_oracle")]["verdict"] == "LOSS"


def test_tier5_dinov2s_16k_dev27_and_unified_table8_headlines():
    s14 = {r["arm_id"]: r for r in _rows("dinov2s_16k_dev27")}
    assert len(s14) == 6
    assert round(float(s14["s14_pca_fp16"]["aupro5"]), 2) == 82.74
    assert round(float(s14["s14_lasq_full"]["aupro5"]), 2) == 82.62
    assert round(float(s14["s14_pca_gptq4_64k"]["aupro5"]), 2) == 81.85
    assert round(float(s14["s14_lasq_16k"]["aupro5"]), 2) == 80.97
    assert round(float(s14["s14_rtn4_peak_16k"]["aupro5"]), 2) == 80.43
    assert round(float(s14["s14_oracle_16k"]["aupro5"]), 2) == 81.20
    sc = {r["contrast"]: r for r in _rows("dinov2s_16k_dev27_contrasts")}
    assert sc["s14_lasq_full_minus_pca_fp16"]["verdict"] == "EQUIV"
    assert sc["s14_lasq_16k_minus_rtn4_peak_16k"]["verdict"] == "INCONC"
    assert sc["s14_lasq_16k_minus_oracle_16k"]["verdict"] == "EQUIV"
    assert sc["s14_lasq_full_minus_lasq_16k"]["verdict"] == "WIN"

    u = {r["arm_id"]: r for r in _rows("systems_unified_table8")}
    assert len(u) == 9
    assert round(float(u["lasq_64k_qr"]["t4_total_p50_ms"]), 2) == 54.86
    assert round(float(u["lasq_64k_qr"]["t4_switch_p50_ms"]), 2) == 4.36
    assert round(float(u["lasq_64k_no_qr"]["t4_switch_p50_ms"]), 2) == 1.72
    assert round(float(u["rp_pca_tight_64k"]["t4_switch_p50_ms"]), 2) == 56.02
    assert round(float(u["s14_lasq_full"]["t4_total_p50_ms"]), 2) == 25.78
    assert round(float(u["vitg_fp32"]["t4_total_p50_ms"]), 2) == 267.20
    assert round(float(u["vitg_codec_64k"]["t4_total_p50_ms"]), 2) == 276.31
    assert round(float(u["lasq_64k_qr"]["cpu4_switch_p50_ms"]), 2) == 8.54
    assert round(float(u["lasq_64k_qr"]["cpu4_score_p50_ms"]), 2) == 6.49

    ms = {r["arm_id"]: r for r in _rows("systems_unified_table8_multisku")}
    assert round(float(ms["lasq_64k_qr"]["rss_delta_mib"]), 2) == 62.71
    assert round(float(ms["pca_fp16"]["rss_delta_mib"]), 2) == 1531.50
    assert round(float(ms["lasq_64k_qr"]["cpu_4t_switches_per_s"]), 1) == 62.4
    assert round(float(ms["lasq_64k_qr"]["gpu_switches_per_s"]), 1) == 225.2

    enc = {r["arm_id"]: r for r in _rows("systems_unified_table8_encode")}
    assert round(float(enc["lasq_64k_qr"]["full_from_cov_p50_ms"]), 2) == 466.33
    assert round(float(enc["rp_pca_tight_64k"]["full_from_cov_p50_ms"]), 2) == 1913.63
    assert round(float(enc["gptq4_quant_only_tier5_parity"]["codec_only_p50_ms"]), 2) == 347.97


def test_local_subspace_lasq_headlines():
    ri = {r["arm_id"]: r for r in _rows("local_subspace_lasq")}
    assert len(ri) == 35
    assert round(float(ri["glob_2s_gptq4_64k"]["aupro5"]), 2) == 89.18
    assert round(float(ri["glob_2s_gptq4_256k"]["aupro5"]), 2) == 90.14
    assert round(float(ri["hyb_k8_b2_gptq_64k"]["aupro5"]), 2) == 87.70
    assert round(float(ri["hyb_k16_b4_gptq_64k"]["aupro5"]), 2) == 80.51
    assert round(float(ri["hyb_k16_oracle_64k"]["aupro5"]), 2) == 80.53
    assert round(float(ri["hyb_k16_b4_rtn_64k"]["aupro5"]), 2) == 71.88
    assert round(float(ri["hyb_k16_b2_gptq_64k"]["aupro5"]), 2) == 85.58
    assert round(float(ri["hyb_k16_b2_rtn_64k"]["aupro5"]), 2) == 51.53
    assert round(float(ri["hyb_k32_b2_gptq_256k"]["aupro5"]), 2) == 90.02
    assert round(float(ri["hyb_k32_b2_gptq_256k"]["pixel_ap"]), 3) == 44.235
    assert round(float(ri["hyb_k32_b2_gptq_256k"]["image_auroc"]), 2) == 89.20
    assert round(float(ri["hyb_k32_b2_gptq_256k"]["multipart_aupro5"]), 3) == 89.675
    assert round(float(ri["hyb_k32_b2_gptq_256k"]["smooth_aupro5"]), 2) == 88.15

    dev = {r["arm_id"]: r for r in _rows("local_subspace_lasq_dev27")}
    assert len(dev) == 87
    assert round(float(dev["glob_2s_gptq4_64k"]["aupro5"]), 2) == 84.39
    assert round(float(dev["hyb_k32_b2_gptq_256k"]["aupro5"]), 2) == 85.02

    lc = {(r["benchmark"], r["contrast"]): r for r in _rows("local_subspace_lasq_contrasts")}
    assert lc[("realiad", "hyb_16k_k4_b2_gptq_vs_rtn")]["verdict"] == "WIN"
    assert lc[("realiad", "hyb_64k_k16_b4_gptq_vs_rtn")]["verdict"] == "WIN"
    assert lc[("realiad", "hyb_64k_k16_b2_gptq_vs_rtn")]["verdict"] == "WIN"
    assert lc[("realiad", "hyb64k_k8b2_vs_glob64k_A5")]["verdict"] == "LOSS"
    assert lc[("realiad", "hyb256k_k32b2_vs_glob64k_A5")]["verdict"] == "WIN"
    assert lc[("realiad", "hyb256k_k32b2_vs_glob256k_IAUC")]["verdict"] == "WIN"
    assert lc[("realiad", "hyb256k_k32b2_vs_LocalSubAD_B_PAP")]["verdict"] == "WIN"
    assert lc[("realiad", "MP7_hyb256k_k32b2_vs_glob256k_A5")]["verdict"] == "WIN"
    assert lc[("realiad", "MP7_hyb256k_k32b2_vs_glob256k_IAUC")]["verdict"] == "WIN"
    assert lc[("realiad", "routing_top2_vs_nearest_64k_A5")]["verdict"] == "WIN"
