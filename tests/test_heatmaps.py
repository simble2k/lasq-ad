"""CPU unit tests for qualitative heatmap extraction, ranking, and rendering."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.extract_heatmaps import (  # noqa: E402
    _sample_stratified_indices,
    compute_expected_normal_score,
    rank_anomalous_samples,
    save_bundle,
    select_ranked_sample,
)
from scripts import render_heatmaps  # noqa: E402


def _make_synthetic_case() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = 64, 64
    masks = np.zeros((3, h, w), dtype=bool)
    masks[:, 20:36, 20:36] = True

    rng = np.random.default_rng(7)
    maps_fp16 = rng.uniform(0.0, 0.2, size=(3, h, w)).astype(np.float32)
    maps_gptq4 = maps_fp16.copy()

    # Sample 0: strong crisp localization
    maps_fp16[0, 20:36, 20:36] += 4.0
    maps_gptq4[0, 20:36, 20:36] += 3.9

    # Sample 1: moderate localization
    maps_fp16[1, 20:36, 20:36] += 1.2
    maps_gptq4[1, 20:36, 20:36] += 1.1
    maps_gptq4[1, 2:18, 2:18] += 1.4

    # Sample 2: failure case (misses defect, high false positive elsewhere)
    maps_fp16[2, 0:20, 0:20] += 3.5
    maps_gptq4[2, 0:20, 0:20] += 3.6

    scores_fp16 = np.array([4.1, 1.5, 3.2], dtype=np.float32)
    scores_gptq4 = np.array([4.0, 1.4, 3.3], dtype=np.float32)
    return masks, maps_fp16, maps_gptq4, scores_fp16, scores_gptq4, np.full((3, h, w, 3), 128, dtype=np.uint8)


def test_stratified_subsampling_covers_all_strata():
    strata = ["A"] * 10 + ["B"] * 10 + ["C"] * 2
    idx = _sample_stratified_indices(strata, max_samples=6, seed=42)
    assert len(idx) == 6
    picked = {strata[i] for i in idx}
    assert picked == {"A", "B", "C"}


def test_ranking_and_selection_best_worst_override():
    masks, maps_fp16, maps_gptq4, s_fp16, s_gptq4, _ = _make_synthetic_case()
    rel_paths = ["ds/cat/cut/000.png", "ds/cat/cut/001.png", "ds/cat/cut/002.png"]
    defect_types = ["cut", "cut", "cut"]

    ranked = rank_anomalous_samples(masks, maps_fp16, maps_gptq4, s_fp16, s_gptq4, rel_paths, defect_types)
    assert len(ranked) == 3

    best = select_ranked_sample(ranked, mode="best")
    worst = select_ranked_sample(ranked, mode="worst")
    override = select_ranked_sample(ranked, mode="best", override_substring="001.png")

    assert best.index == 0
    assert worst.index == 2
    assert override.index == 1
    assert best.aupro5_gptq4 > worst.aupro5_gptq4


def test_shared_color_limits_anchored_to_fp16():
    fp16 = np.linspace(0.0, 10.0, 1000, dtype=np.float32).reshape(25, 40)
    vmin, vmax = render_heatmaps.shared_color_limits(fp16)
    assert 0.0 <= vmin < 1.0
    assert 9.5 <= vmax <= 10.0


def test_bundle_save_and_render_end_to_end(tmp_path):
    masks, maps_fp16, maps_gptq4, s_fp16, s_gptq4, rgbs = _make_synthetic_case()
    b_mvtec = tmp_path / "bundles" / "mvtec_selected.npz"
    b_realiad = tmp_path / "bundles" / "realiad_selected.npz"

    rec_main = {
        "dataset": "mvtec_ad",
        "category": "leather",
        "selection_mode": "best",
        "rel_path": "leather/test/cut/000.png",
        "defect_type": "cut",
        "rgb_256": rgbs[0],
        "gt_mask": masks[0],
        "map_fp16": maps_fp16[0],
        "map_gptq4": maps_gptq4[0],
        "img_score_fp16": float(s_fp16[0]),
        "img_score_gptq4": float(s_gptq4[0]),
        "img_aupro5_fp16": 98.5,
        "img_aupro5_gptq4": 98.4,
        "img_pixel_ap_fp16": 86.0,
        "img_pixel_ap_gptq4": 85.2,
        "kib_fp16": 1595.0,
        "kib_gptq4": 63.9,
    }
    rec_fail = {
        "dataset": "realiad",
        "category": "toothbrush",
        "selection_mode": "worst",
        "rel_path": "toothbrush/NG/AK/002.png",
        "defect_type": "AK",
        "rgb_256": rgbs[2],
        "gt_mask": masks[2],
        "map_fp16": maps_fp16[2],
        "map_gptq4": maps_gptq4[2],
        "img_score_fp16": float(s_fp16[2]),
        "img_score_gptq4": float(s_gptq4[2]),
        "img_aupro5_fp16": 24.0,
        "img_aupro5_gptq4": 23.5,
        "img_pixel_ap_fp16": 15.0,
        "img_pixel_ap_gptq4": 14.8,
        "kib_fp16": 1680.0,
        "kib_gptq4": 63.9,
    }

    save_bundle(b_mvtec, [rec_main], {"leather": []})
    save_bundle(b_realiad, [rec_fail], {"toothbrush": []})

    out_dir = tmp_path / "rendered"
    rc = render_heatmaps.main(["--bundles", str(b_mvtec), str(b_realiad), "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "fig_qualitative_main.png").is_file()
    assert not (out_dir / "fig_qualitative_main.svg").exists()
    assert (out_dir / "fig_qualitative_failures.png").is_file()
    assert (out_dir / "panels" / "mvtec_ad_leather.png").is_file()
    assert (out_dir / "panels" / "realiad_toothbrush_failure.png").is_file()

    rc_svg = render_heatmaps.main(["--bundles", str(b_mvtec), "--out-dir", str(tmp_path / "svg_out"), "--svg"])
    assert rc_svg == 0
    assert (tmp_path / "svg_out" / "fig_qualitative_main.svg").is_file()

    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert len(meta["main"]) == 1
    assert len(meta["failures"]) == 1
    assert meta["main"][0]["shared_vmin"] < meta["main"][0]["shared_vmax"]


def test_expected_normal_score_and_bundle_calibration(tmp_path):
    import torch

    covs = [torch.diag(torch.tensor([10.0, 2.0, 0.5, 0.1], dtype=torch.float64)) for _ in range(2)]
    q_minor = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    q_top = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    bank_minor = {"header": {"sw": [0.4, 0.6]}, "heads": [{"Q": q_minor, "m": 2, "side": "minor"}] * 2}
    bank_top = {"header": {"sw": [0.4, 0.6]}, "heads": [{"Q": q_top, "m": 2, "side": "top"}] * 2}
    assert np.isclose(compute_expected_normal_score(bank_minor, covs), 0.6)
    assert np.isclose(compute_expected_normal_score(bank_top, covs), 0.6)

    masks, maps_fp16, maps_gptq4, s_fp16, s_gptq4, rgbs = _make_synthetic_case()
    b = tmp_path / "cal.npz"
    save_bundle(b, [{
        "dataset": "mvtec_ad", "category": "leather", "selection_mode": "best",
        "rel_path": "leather/000.png", "defect_type": "cut",
        "rgb_256": rgbs[0], "gt_mask": masks[0],
        "map_fp16": maps_fp16[0] * 4.0, "map_gptq4": maps_gptq4[0],
        "img_score_fp16": float(s_fp16[0]), "img_score_gptq4": float(s_gptq4[0]),
        "img_aupro5_fp16": 98.0, "img_aupro5_gptq4": 98.0,
        "img_pixel_ap_fp16": 85.0, "img_pixel_ap_gptq4": 85.0,
        "kib_fp16": 1600.0, "kib_gptq4": 64.0,
        "norm_baseline_fp16": 4.0, "norm_baseline_gptq4": 1.0,
    }], {"leather": []})
    loaded = render_heatmaps.load_bundles([b])
    assert np.allclose(loaded[0]["map_fp16"], maps_fp16[0], atol=1e-5)


def test_multi_model_pool_bundle_gallery_and_figures(tmp_path):
    from scripts import build_fig_qualitative, build_qualitative_gallery

    masks, maps_fp16, maps_gptq4, s_fp16, s_gptq4, rgbs = _make_synthetic_case()
    records = [
        {
            "dataset": "mvtec_ad",
            "category": "leather",
            "slot": "best_1",
            "class_role": "best",
            "rel_path": "leather/test/cut/000.png",
            "defect_type": "cut",
            "view": "single",
            "is_normal": False,
            "mask_area_pct": float(masks[0].mean() * 100.0),
            "rgb_256": rgbs[0],
            "gt_mask": masks[0],
            "maps": {
                "pca_fp16": maps_fp16[0],
                "comp_int8": maps_gptq4[0],
                "lasq_ad": maps_gptq4[0],
                "comp_rtn4": maps_fp16[0] * 0.5,
                "pca_ldct_gptq4": maps_fp16[0] * 0.8,
                "subspacead_g": maps_fp16[0],
            },
            "aupro5": {"pca_fp16": 98.5, "comp_int8": 98.4, "lasq_ad": 98.3, "comp_rtn4": 55.0, "pca_ldct_gptq4": 80.0, "subspacead_g": 98.2},
            "pixel_ap": {"pca_fp16": 85.0, "comp_int8": 84.5, "lasq_ad": 84.2, "comp_rtn4": 30.0, "pca_ldct_gptq4": 60.0, "subspacead_g": 85.1},
            "scores": {"pca_fp16": float(s_fp16[0]), "comp_int8": float(s_gptq4[0]), "lasq_ad": float(s_gptq4[0]), "comp_rtn4": 1.2, "pca_ldct_gptq4": 2.0, "subspacead_g": 4.0},
            "kib": {"pca_fp16": 1600.0, "comp_int8": 255.0, "lasq_ad": 64.0, "comp_rtn4": 64.0, "pca_ldct_gptq4": 64.0, "subspacead_g": 5857.0},
            "norm_baseline": {"pca_fp16": 1.0, "comp_int8": 1.0, "lasq_ad": 1.0, "comp_rtn4": 1.0, "pca_ldct_gptq4": 1.0, "subspacead_g": 1.0},
        },
        {
            "dataset": "mvtec_ad",
            "category": "leather",
            "slot": "normal",
            "class_role": "best",
            "rel_path": "leather/test/good/000.png",
            "defect_type": "good",
            "view": "single",
            "is_normal": True,
            "mask_area_pct": 0.0,
            "rgb_256": rgbs[1],
            "gt_mask": np.zeros_like(masks[1], dtype=bool),
            "maps": {
                "pca_fp16": maps_fp16[1],
                "comp_int8": maps_gptq4[1],
                "lasq_ad": maps_gptq4[1],
                "comp_rtn4": maps_fp16[1] * 0.5,
                "pca_ldct_gptq4": maps_fp16[1] * 0.8,
            },
            "aupro5": {"pca_fp16": float("nan"), "comp_int8": float("nan"), "lasq_ad": float("nan"), "comp_rtn4": float("nan"), "pca_ldct_gptq4": float("nan")},
            "pixel_ap": {"pca_fp16": float("nan"), "comp_int8": float("nan"), "lasq_ad": float("nan"), "comp_rtn4": float("nan"), "pca_ldct_gptq4": float("nan")},
            "scores": {"pca_fp16": 1.0, "comp_int8": 1.0, "lasq_ad": 1.0, "comp_rtn4": 1.1, "pca_ldct_gptq4": 1.2},
            "kib": {"pca_fp16": 1600.0, "comp_int8": 255.0, "lasq_ad": 64.0, "comp_rtn4": 64.0, "pca_ldct_gptq4": 64.0},
            "norm_baseline": {"pca_fp16": 1.0, "comp_int8": 1.0, "lasq_ad": 1.0, "comp_rtn4": 1.0, "pca_ldct_gptq4": 1.0},
        },
    ]

    bundle = tmp_path / "pool_selected.npz"
    build_qualitative_gallery.save_pool_bundle(records, bundle)
    loaded = build_qualitative_gallery.load_pool_records([bundle])
    assert len(loaded) == 2
    by_slot = {r["slot"]: r for r in loaded}
    assert "subspacead_g" in by_slot["best_1"]["maps"]
    assert "subspacead_g" not in by_slot["normal"]["maps"]

    gal_dir = tmp_path / "gallery"
    assert build_qualitative_gallery.main(["--inputs", str(bundle), "--out-dir", str(gal_dir)]) == 0
    assert (gal_dir / "index.html").is_file()

    fig_dir = tmp_path / "figs"
    assert build_fig_qualitative.main(["--inputs", str(bundle), "--preset", "all", "--out-dir", str(fig_dir)]) == 0
    for stem in (
        "fig_paper_dataset_overview",
        "fig_paper_qualitative_main",
        "fig_paper_qualitative_main_5col",
        "fig_paper_qualitative_ablation",
    ):
        assert (fig_dir / f"{stem}.pdf").is_file()
        assert (fig_dir / f"{stem}.png").is_file()


def test_build_paper_plots_smoke(tmp_path):
    from scripts import build_paper_plots

    assert build_paper_plots.main(["--out-dir", str(tmp_path)]) == 0
    for stem in (
        "fig_paper_tradeoff",
        "fig_paper_budget",
        "fig_paper_subspacead_g",
        "fig_paper_realiad_per_class",
        "fig_paper_latency_vram",
    ):
        assert (tmp_path / f"{stem}.pdf").is_file()
        assert (tmp_path / f"{stem}.png").is_file()


def test_default_bundles_skip_the_multi_model_bundle():
    paths = render_heatmaps.default_bundles(REPO / "assets" / "heatmaps")
    names = {p.name for p in paths}
    assert {"mvtec_selected.npz", "visa_selected.npz", "realiad_selected.npz"} <= names
    assert "paper_qualitative_selected.npz" not in names
    assert render_heatmaps.load_bundles(paths)
