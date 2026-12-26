"""Naming gate: every legacy label in data/ maps to exactly one technique-chain name."""

from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys

import pytest

from lasq_ad.bank import RECIPES
from lasq_ad.naming import (
    ARM_TO_METHOD,
    ARM_VARIANTS,
    EXCLUDED_ARMS,
    METHOD_BY_NAME,
    METHODS,
    UnknownLegacyName,
    parse_legacy,
)

REPO = Path(__file__).resolve().parents[1]
LABEL_COLUMNS = ("arm", "model", "tag", "variant")


def _data_labels():
    for path in sorted((REPO / "data").rglob("*.csv")):
        if path.name == "MANIFEST.csv":
            continue
        with open(path, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        col = next((c for c in LABEL_COLUMNS if rows and c in rows[0]), None)
        if col is None:
            continue
        for r in rows:
            yield path.relative_to(REPO).as_posix(), r[col], r.get("backbone") or None, r.get("side") or None


def test_every_data_label_is_mapped_or_explicitly_excluded():
    unmapped = set()
    for path, label, backbone, side in _data_labels():
        if label in EXCLUDED_ARMS:
            continue
        try:
            parsed = parse_legacy(label, backbone=backbone, side=side)
        except UnknownLegacyName:
            unmapped.add((path, label))
            continue
        assert parsed.method in METHOD_BY_NAME
    assert not unmapped, f"unmapped legacy labels: {sorted(unmapped)}"


def test_names_are_unique_and_tables_point_to_real_methods():
    names = [m.name for m in METHODS]
    assert len(names) == len(set(names))
    assert set(ARM_TO_METHOD.values()) <= set(names)
    assert {m for m, _ in ARM_VARIANTS.values()} <= set(names)
    assert set(RECIPES) <= set(names)


def test_names_follow_the_technique_chain():
    for m in METHODS:
        if m.stores in ("Comp", "PCA", "Adapt"):
            assert m.name.startswith(m.stores + "-")
            if m.rotation not in ("none",):
                assert f"-{m.rotation}-" in m.name
            if m.quantizer in ("RTN", "Clip", "GPTQ"):
                assert f"{m.quantizer}{m.bits}" in m.name


@pytest.mark.parametrize("label,expected", [
    ("S2_gptq_int4", ("Comp-LDCT-GPTQ4", "", "392+784")),
    ("Bplus_int8", ("Comp-INT8", "", "392+784")),
    ("adaptive_int8_256k", ("Comp-INT8", "256k", "392+784")),
    ("top_fp16_full", ("PCA-FP16", "full", "392+784")),
    ("adaptive_int4_dct_64k", ("Comp-DCT2D-RTN4", "64k", "392+784")),
    ("C1_left_dct_rtn", ("Comp-LDCT-RTN4", "", "392+784")),
    ("single_784_S2", ("Comp-LDCT-GPTQ4", "", "784")),
    ("mid_5_8__S2_64k", ("Comp-LDCT-GPTQ4", "64k", "392+784")),
    ("coreset_pq_K16_64k", ("Coreset-PQ16-1NN", "64k", "392+784")),
    ("top_left_dct_s2", ("PCA-LDCT-GPTQ4", "", "392+784")),
])
def test_known_translations(label, expected):
    p = parse_legacy(label)
    assert (p.method, p.budget, p.scales) == expected


@pytest.mark.parametrize("label,kw,expected", [
    ("M5_core_raw_nocal_noctx_blur", {}, ("Comp-DCT2D-RTN4", "full", "5-8", "")),
    ("M5_alpha0.0_ctx1", {}, ("Comp-DCT2D-RTN4", "full", "5-8", "+ spatial calibration (alpha 0) + K-means context head")),
    ("M5_blocks5to9_core", {}, ("Comp-DCT2D-RTN4", "full", "5-9", "")),
    ("b59_adaptive_int8_256k", {}, ("Comp-INT8", "256k", "5-9", "")),
    ("Projected_S2", {}, ("Comp-LDCT-ProjGPTQ4", "", "5-8", "")),
    ("DPLO_sw3", {}, ("Comp-LDCT-DPLO4", "", "5-8", "3 sweeps")),
    ("S2_gptq", {}, ("Comp-LDCT-GPTQ4", "", "5-8", "")),
    ("int4_raw", {"side": "top"}, ("PCA-RTN4", "", "5-8", "")),
    ("fp32_sT_top_64k", {}, ("PCA-FP32", "64k", "5-8", "")),
])
def test_round2_translations(label, kw, expected):
    p = parse_legacy(label, **kw)
    assert (p.method, p.budget, p.blocks, p.variant) == expected


def test_v3_ambiguity_is_resolved():
    """'v3' meant C0 in the registry and S2 on the slides: the two now have different names."""
    assert parse_legacy("C0").method == "Comp-DCT2D-RTN4"
    assert parse_legacy("S2").method == "Comp-LDCT-GPTQ4"


def test_adaptive_banks_on_other_backbones_are_not_called_complement():
    assert parse_legacy("Bplus_full", backbone="wrn50").method == "Adapt-INT8"
    assert parse_legacy("Bplus_full", backbone="dinov2_b14_mid_5_8").method == "Comp-INT8"
    assert parse_legacy("adaptive_S2", backbone="clip_b16").method == "Adapt-LDCT-GPTQ4"


def test_qr_off_controls_get_a_suffix():
    assert parse_legacy("adaptive_int8_64k_qr0").label == "Comp-INT8-noQR"
    assert parse_legacy("B1").label == "Comp-INT8-noQR"
    assert parse_legacy("no_qr").label == "Comp-LDCT-GPTQ4-noQR"


@pytest.mark.parametrize("label,backbone,expected", [
    ("int8_adaptive_64k", "dinov2_b14", ("Comp-INT8", "64k", "DINOv2-B/14-reg4", "")),
    ("tau_0.995", "dinov2_b14", ("Comp-LDCT-GPTQ4", "64k", "DINOv2-B/14-reg4", "tau=0.995")),
    ("tau_0.95", "dinov2_b14", ("Adapt-LDCT-GPTQ4", "64k", "DINOv2-B/14-reg4", "tau=0.95")),
    ("gamma_1e-3", "dinov2_b14", ("Comp-LDCT-GPTQ4", "64k", "DINOv2-B/14-reg4", "damping gamma=1e-3")),
    ("order_natural", "dinov2_b14", ("Comp-LDCT-GPTQ4", "64k", "DINOv2-B/14-reg4", "act-order=natural")),
    ("s2_minor_64k", "dinov2_s14", ("Comp-LDCT-GPTQ4", "64k", "DINOv2-S/14-reg4", "")),
    ("s2_adaptive_64k", "wrn50", ("Adapt-LDCT-GPTQ4", "64k", "WideResNet-50", "")),
    ("s2_top_64k", "clip_b16", ("PCA-LDCT-GPTQ4", "64k", "CLIP ViT-B/16", "")),
    ("fp16_top_full", "wrn50", ("PCA-FP16", "full", "WideResNet-50", "")),
    ("s2_adaptive_64k", "dinov2_b14", ("Comp-LDCT-GPTQ4", "64k", "DINOv2-B/14-reg4", "")),
    ("fp32_oracle_64k", "dinov2_b14", ("Comp-FP32", "64k", "DINOv2-B/14-reg4", "")),
    ("gptq_h_diag_64k", "dinov2_b14", ("Comp-LDCT-GPTQ4", "64k", "DINOv2-B/14-reg4", "Hessian=diag")),
    ("res_392_518_s2_64k", "dinov2_b14", ("Comp-LDCT-GPTQ4", "64k", "DINOv2-B/14-reg4", "")),
    ("blk_midplus_5_9_s2_64k", "dinov2_b14", ("Comp-LDCT-GPTQ4", "64k", "DINOv2-B/14-reg4", "")),
])
def test_benchmark_100pct_translations(label, backbone, expected):
    p = parse_legacy(label, backbone=backbone)
    assert (p.method, p.budget, p.backbone, p.variant) == expected


def test_naming_doc_is_up_to_date():
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "make_naming_doc.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
