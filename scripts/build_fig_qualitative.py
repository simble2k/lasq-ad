"""Publication-grade Springer LNCS Qualitative Figure Builder (300 DPI PDF + PNG).

Builds a comprehensive, honest suite of publication figures directly from the
qualitative pool (.zip / bundles/*.npz) and an optional ``selected_rows.json``
exported from ``scripts/build_qualitative_gallery.py``.

Presets:
  --preset dataset_overview
      3-dataset mosaic (MVTec AD, VisA, Real-IAD; 3 classes/dataset) showing
      Normal (OK) and two distinct defective samples with GT mask overlays.
  --preset paper_main (default)
      6 columns: Input | GT Mask | LASQ-AD (64 KiB) | Comp-INT8 (256 KiB) | PCA-FP16 (uncomp.) | SubspaceAD-G (ViT-g)
      Uses only flagship classes with SubspaceAD-G heatmaps (4 Strengths + 3 Honest Failures) for 100% column consistency.
  --preset paper_main_5col
      5 columns: Input | GT Mask | LASQ-AD (64 KiB) | PCA-FP16 (uncomp.) | SubspaceAD-G (ViT-g)
      Compact 5-column variant on the same 7 flagship rows (no Comp-INT8 column).
  --preset ablation
      6 columns: Input | GT Mask | LASQ-AD (64 KiB) | Comp-INT8 (256 KiB) | Comp-RTN4 (64 KiB) | PCA-LDCT-GPTQ4 (64 KiB)
      Demonstrates visually why DCT+GPTQ and storing the Complement are essential.
  --preset all
      Generates all four publication presets (dataset_overview, paper_main, paper_main_5col, ablation)
      and optionally packs a compact selected-rows .npz bundle via --export-selected-bundle.

Usage:
    python scripts/build_fig_qualitative.py --inputs ../qualitative_pool_all.zip --preset all
    python scripts/build_fig_qualitative.py --inputs assets/heatmaps/bundles/paper_qualitative_selected.npz --preset all
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors, gridspec  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_qualitative_gallery import (  # noqa: E402
    DATASET_DISPLAY,
    load_pool_records,
    make_gt_overlay,
    own_color_limits,
    save_pool_bundle,
    shared_color_limits,
)

DEFAULT_ASSETS_DIR = REPO_ROOT / "assets" / "heatmaps"

# Balanced default selections ("strengths + honest limitations")
# Both paper_main (6-col) and paper_main_5col (5-col) use the 7 flagship classes
# that all carry Stage 2 SubspaceAD-G heatmaps so every column is 100% uniform.
DEFAULT_MAIN_SELECTION: list[dict[str, str]] = [
    # Strengths across all 3 datasets (all with SubspaceAD-G)
    {"dataset": "mvtec_ad", "category": "leather",        "slot": "best_1",  "group": "success"},
    {"dataset": "visa",     "category": "cashew",         "slot": "best_1",  "group": "success"},
    {"dataset": "realiad",  "category": "eraser",         "slot": "best_1",  "group": "success"},
    {"dataset": "realiad",  "category": "porcelain_doll", "slot": "best_1",  "group": "success"},
    # Honest Failures across all 3 datasets (all with SubspaceAD-G)
    {"dataset": "mvtec_ad", "category": "transistor",     "slot": "worst_1", "group": "failure"},
    {"dataset": "visa",     "category": "pcb4",           "slot": "worst_1", "group": "failure"},
    {"dataset": "realiad",  "category": "toothbrush",     "slot": "worst_1", "group": "failure"},
]

DEFAULT_MAIN_5COL_SELECTION: list[dict[str, str]] = list(DEFAULT_MAIN_SELECTION)

DEFAULT_ABLATION_SELECTION: list[dict[str, str]] = [
    {"dataset": "mvtec_ad", "category": "cable",      "slot": "contrast_ablation", "group": "success"},
    {"dataset": "mvtec_ad", "category": "screw",      "slot": "contrast_ablation", "group": "success"},
    {"dataset": "visa",     "category": "pcb4",       "slot": "contrast_ablation", "group": "success"},
    {"dataset": "visa",     "category": "chewinggum", "slot": "contrast_int8",     "group": "failure"},
    {"dataset": "realiad",  "category": "switch",     "slot": "contrast_ablation", "group": "success"},
    {"dataset": "realiad",  "category": "regulator",  "slot": "contrast_ablation", "group": "success"},
]

DEFAULT_NORMAL_SELECTION: list[dict[str, str]] = [
    {"dataset": "mvtec_ad", "category": "cable",      "slot": "normal", "group": "success"},
    {"dataset": "mvtec_ad", "category": "metal_nut",  "slot": "normal", "group": "success"},
    {"dataset": "visa",     "category": "pcb4",       "slot": "normal", "group": "success"},
    {"dataset": "visa",     "category": "cashew",     "slot": "normal", "group": "success"},
    {"dataset": "realiad",  "category": "switch",     "slot": "normal", "group": "success"},
    {"dataset": "realiad",  "category": "eraser",     "slot": "normal", "group": "success"},
]

DEFAULT_DATASET_OVERVIEW_CLASSES: list[tuple[str, str, tuple[str, str, str]]] = [
    # (dataset, category, (normal_slot, defect1_slot, defect2_slot))
    ("mvtec_ad", "leather",    ("normal", "best_1", "best_2")),
    ("mvtec_ad", "metal_nut",  ("normal", "best_1", "best_2")),
    ("mvtec_ad", "transistor", ("normal", "best_1", "worst_1")),
    ("visa",     "cashew",     ("normal", "best_1", "best_2")),
    ("visa",     "capsules",   ("normal", "best_1", "best_2")),
    ("visa",     "pcb4",       ("normal", "best_1", "worst_1")),
    ("realiad",  "eraser",         ("normal", "best_1", "best_2")),
    ("realiad",  "porcelain_doll", ("normal", "best_1", "best_2")),
    ("realiad",  "toothbrush",     ("normal", "best_1", "worst_1")),
]

COL_TITLES: dict[str, str] = {
    "lasq_ad": "LASQ-AD\n(64 KiB)",
    "comp_int8": "Comp-INT8\n(256 KiB)",
    "pca_fp16": "PCA-FP16\n(uncomp.)",
    "comp_ldct_rtn4": "Comp-LDCT-\nRTN4 (64 KiB)",
    "comp_rtn4": "Comp-RTN4\n(64 KiB)",
    "pca_ldct_gptq4": "PCA-LDCT-\nGPTQ4 (64 KiB)",
    "patchcore_edge": "PatchCore-Edge\n(6.2 MiB)",
    "subspacead_g": "SubspaceAD-G\n(ViT-g)",
    "baseline_auto": "Baseline\n(SubG / PCE)",
}

PRESET_SPECS: dict[str, dict[str, Any]] = {
    "paper_main": {
        "cols": ["lasq_ad", "comp_int8", "pca_fp16", "subspacead_g"],
        "selection": DEFAULT_MAIN_SELECTION,
        "stem": "fig_paper_qualitative_main",
    },
    "paper_main_5col": {
        "cols": ["lasq_ad", "pca_fp16", "subspacead_g"],
        "selection": DEFAULT_MAIN_5COL_SELECTION,
        "stem": "fig_paper_qualitative_main_5col",
    },
    "ablation": {
        "cols": ["lasq_ad", "comp_int8", "comp_rtn4", "pca_ldct_gptq4"],
        "selection": DEFAULT_ABLATION_SELECTION,
        "stem": "fig_paper_qualitative_ablation",
    },
    "normal_leakage": {
        "cols": ["lasq_ad", "comp_int8", "comp_rtn4", "pca_ldct_gptq4"],
        "selection": DEFAULT_NORMAL_SELECTION,
        "stem": "fig_paper_qualitative_normal",
    },
}


def resolve_rows(
    records: list[dict[str, Any]],
    wanted: list[dict[str, str]],
) -> list[tuple[dict[str, Any], str]]:
    """Match requested (dataset, category, slot) entries, falling back cleanly if subset pool is used."""
    by_key = {(r["dataset"], r["category"], r["slot"]): r for r in records}
    resolved: list[tuple[dict[str, Any], str]] = []
    for item in wanted:
        k = (item["dataset"], item["category"], item["slot"])
        if k in by_key:
            resolved.append((by_key[k], item.get("group", "success")))
    if resolved:
        return resolved
    # Fallback for smoke tests / partial pools: pick up to 6 diverse available records
    want_normal = all(item.get("slot") == "normal" for item in wanted)
    for r in records:
        if want_normal and not r["is_normal"]:
            continue
        if not want_normal and r["is_normal"]:
            continue
        grp = "failure" if r["slot"].startswith("worst") else "success"
        resolved.append((r, grp))
        if len(resolved) >= 6:
            break
    if not resolved:
        for r in records[:6]:
            resolved.append((r, "success"))
    return resolved


def render_gt_panel(rgb_256: np.ndarray, gt_mask: np.ndarray, *, gt_style: str = "binary") -> np.ndarray:
    """Render GT mask as pure white-on-black binary bitmask (paper standard) or RGB overlay."""
    if gt_style == "overlay":
        return make_gt_overlay(rgb_256, gt_mask)
    mask = np.asarray(gt_mask, dtype=bool)
    out = np.zeros((*mask.shape, 3), dtype=np.float32)
    out[mask] = 1.0
    return out


def build_heatmap_figure(
    rows: list[tuple[dict[str, Any], str]],
    model_cols: list[str],
    out_pdf: Path,
    out_png: Path,
    *,
    cmap_name: str = "turbo",
    alpha: float = 0.50,
    gt_style: str = "binary",
    gt_contour: bool = False,
) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n_rows = len(rows)
    n_cols = 2 + len(model_cols)  # Input + GT + models

    # Springer LNCS \textwidth = 12.2 cm = 4.803 in
    fig_w = 4.803
    tile_in = (fig_w * 0.80) / n_cols
    row_h = tile_in + 0.145
    fig_h = min(7.35, 0.34 + n_rows * row_h + 0.08)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    gs = gridspec.GridSpec(
        n_rows,
        n_cols + 1,
        figure=fig,
        left=0.155,
        right=0.935,
        top=1.0 - 0.30 / fig_h,
        bottom=0.02,
        width_ratios=[1.0] * n_cols + [0.075],
        wspace=0.055,
        hspace=0.28,
    )

    cmap_obj = plt.get_cmap(cmap_name)
    all_normal = all(r["is_normal"] for r, _ in rows)
    col_headers = [
        "Input (OK)" if all_normal else "Input",
        "GT (No Defect)" if all_normal else "GT Mask",
    ] + [COL_TITLES.get(c, c) for c in model_cols]

    # Sort success rows first, then failure/limitation rows so a clean dashed separator can be drawn
    ordered = [x for x in rows if x[1] == "success"] + [x for x in rows if x[1] != "success"]
    first_fail_idx = next((i for i, (_, g) in enumerate(ordered) if g != "success"), None)

    row_axes_left: list[plt.Axes] = []

    for r_idx, (rec, grp) in enumerate(ordered):
        ref_key = "pca_fp16" if "pca_fp16" in rec["maps"] else next(iter(rec["maps"]))
        vmin, vmax = shared_color_limits(rec["maps"][ref_key], is_normal=rec["is_normal"])
        shared_norm = colors.Normalize(vmin=vmin, vmax=vmax)
        gt_vis = render_gt_panel(rec["rgb_256"], rec["gt_mask"], gt_style=gt_style)

        # Input
        ax0 = fig.add_subplot(gs[r_idx, 0])
        ax0.imshow(rec["rgb_256"])
        ax0.set_xticks([]); ax0.set_yticks([])
        row_axes_left.append(ax0)

        ds_short = {"mvtec_ad": "MVTec", "visa": "VisA", "realiad": "Real-IAD"}.get(rec["dataset"], rec["dataset"])
        cat_lbl = rec["category"].replace("_", " ")
        tag_sub = "normal" if rec["is_normal"] else f"{rec['defect_type']}"
        if rec["view"] not in ("single", ""):
            tag_sub += f" ({rec['view']})"
        if grp != "success":
            tag_sub += "\n[limit]" if rec["slot"] == "contrast_int8" else "\n[fail]"

        pos0 = ax0.get_position()
        fig.text(
            pos0.x0 - 0.012,
            0.5 * (pos0.y0 + pos0.y1),
            f"{ds_short}\n{cat_lbl}\n{tag_sub}",
            ha="right",
            va="center",
            fontsize=5.4,
            color="#8b1e1e" if grp != "success" else "#1a1a1a",
            linespacing=1.12,
        )

        # GT Mask
        ax1 = fig.add_subplot(gs[r_idx, 1])
        ax1.imshow(gt_vis)
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_xlabel("0.0%" if rec["is_normal"] else f"{rec['mask_area_pct']:.1f}%", fontsize=4.8, color="#444444", labelpad=1.5)

        if r_idx == 0:
            ax0.set_title(col_headers[0], fontsize=5.8, fontweight="bold", pad=3.5)
            ax1.set_title(col_headers[1], fontsize=5.8, fontweight="bold", pad=3.5)

        for c_off, col_spec in enumerate(model_cols):
            ax = fig.add_subplot(gs[r_idx, 2 + c_off])
            if col_spec == "baseline_auto":
                mk = (
                    "subspacead_g"
                    if "subspacead_g" in rec["maps"]
                    else ("patchcore_edge" if "patchcore_edge" in rec["maps"] else None)
                )
            else:
                mk = col_spec if col_spec in rec["maps"] else None

            if mk is not None:
                hmap = rec["maps"][mk]
                norm_use = (
                    colors.Normalize(*own_color_limits(hmap, is_normal=rec["is_normal"]))
                    if mk == "patchcore_edge"
                    else shared_norm
                )
                ax.imshow(rec["rgb_256"])
                ax.imshow(hmap, cmap=cmap_obj, norm=norm_use, alpha=alpha, interpolation="bilinear")
                if gt_contour and not rec["is_normal"] and rec["gt_mask"].any():
                    ax.contour(rec["gt_mask"].astype(np.float32), levels=[0.5], colors=["white"], linewidths=0.55)
                if rec["is_normal"]:
                    peak = float(hmap.max())
                    ax.set_xlabel(f"max {peak:.1f}×", fontsize=4.8, color="#222222", labelpad=1.5)
                else:
                    pro = rec["aupro5"].get(mk, float("nan"))
                    lbl_prefix = (
                        "SubG "
                        if (col_spec == "baseline_auto" and mk == "subspacead_g")
                        else ("PCE " if col_spec == "baseline_auto" else "")
                    )
                    if not math.isnan(pro):
                        ax.set_xlabel(f"{lbl_prefix}{pro:.1f}", fontsize=4.9, color="#222222", labelpad=1.5)
            else:
                ax.set_facecolor("#f3f3f3")
                ax.text(0.5, 0.5, "--", ha="center", va="center", fontsize=6.0, color="#888888", transform=ax.transAxes)

            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#1f5fa8" if mk == "lasq_ad" else ("#1e7b45" if mk == "comp_int8" else "#666666"))
                sp.set_linewidth(0.85 if mk in ("lasq_ad", "comp_int8") else 0.45)
            if r_idx == 0:
                ax.set_title(col_headers[2 + c_off], fontsize=5.6, fontweight="bold", pad=3.5)

        for sp in list(ax0.spines.values()) + list(ax1.spines.values()):
            sp.set_edgecolor("#666666")
            sp.set_linewidth(0.45)

        cax = fig.add_subplot(gs[r_idx, n_cols])
        sm = plt.cm.ScalarMappable(norm=shared_norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.ax.tick_params(labelsize=4.6, colors="#444444", length=1.5, pad=1.2)
        cbar.set_ticks([vmin, vmax])
        cbar.set_ticklabels([f"{vmin:.1f}×", f"{vmax:.1f}×"])
        cbar.outline.set_linewidth(0.4)

    # Dashed horizontal separator between success & failure/limitation blocks
    if first_fail_idx is not None and 0 < first_fail_idx < n_rows:
        p_above = row_axes_left[first_fail_idx - 1].get_position()
        p_below = row_axes_left[first_fail_idx].get_position()
        y_mid = 0.5 * (p_above.y0 + p_below.y1) - 0.004
        fig.add_artist(
            plt.Line2D(
                [0.02, 0.96],
                [y_mid, y_mid],
                transform=fig.transFigure,
                color="#8b1e1e",
                linewidth=0.75,
                linestyle="--",
            )
        )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", dpi=300)
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)
    print(f"[fig] Saved {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KiB) & {out_png}")


def build_dataset_overview_figure(
    records: list[dict[str, Any]],
    out_pdf: Path,
    out_png: Path,
    *,
    class_specs: list[tuple[str, str, tuple[str, str, str]]] | None = None,
    gt_style: str = "binary",
) -> list[dict[str, Any]]:
    """Build a crisp Springer LNCS 3-dataset overview mosaic (Normal + 2 GT-overlaid defects per class)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    by_key = {(r["dataset"], r["category"], r["slot"]): r for r in records}
    specs = class_specs or DEFAULT_DATASET_OVERVIEW_CLASSES

    resolved_rows: list[tuple[str, str, list[dict[str, Any]]]] = []
    used_records: list[dict[str, Any]] = []
    for ds, cat, slots in specs:
        picked = [by_key[(ds, cat, sl)] for sl in slots if (ds, cat, sl) in by_key]
        if len(picked) == 3:
            resolved_rows.append((ds, cat, picked))
            used_records.extend(picked)

    # Fallback for tiny synthetic / partial pools
    if not resolved_rows:
        by_cat: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in records:
            by_cat.setdefault((r["dataset"], r["category"]), []).append(r)
        for (ds, cat), recs in list(by_cat.items())[:9]:
            picked = recs[:3]
            while len(picked) < 3:
                picked.append(recs[-1])
            resolved_rows.append((ds, cat, picked))
            used_records.extend(picked)

    n_rows = len(resolved_rows)
    # 3 blocks side-by-side if 9 rows (3 datasets x 3 classes) -> 3 rows x 9 columns?
    # Better for LNCS \textwidth (12.2 cm): 3 rows (one per dataset) x 3 classes = 9 triplets
    # OR 9 compact rows x 5 cols? Actually: 3 dataset groups × 3 rows = 9 rows × 3 cols? Too narrow!
    # Best LNCS layout: 3 columns of classes? No: 3 datasets vertically, each with 3 classes side-by-side
    # -> 3 rows × 6 cols (Input Normal | Defect+GT per class) OR 3×3 triplets (9 cols is tight).
    # Even cleaner: 9 classes arranged in 3 rows × 3 classes, each class showing [Normal | Defect + GT] = 6 image tiles per row!
    # Wait: user wants Normal + 2 Defects OR Normal + Defect + GT!
    # Let's check: 6 tiles across 4.803 in -> each tile is 0.72 in (~1.8 cm), super crisp and readable!
    # Let's show per class: [Normal | Defect 1 (GT) | Defect 2 (GT)] in a 3-column × 3-row block? No, 3×3=9 tiles across 4.8 in = 0.48 in (still decent, like samples.pdf!).
    # Better yet: 3 datasets as 3 visual sections, each having 3 classes as 3 rows? No, 3 datasets side-by-side vs stacked:
    # Let's do 3 rows (MVTec AD, VisA, Real-IAD) × 3 classes per row × 2 tiles per class [Normal | Defect+GT] = 6 crisp tiles/row!
    # OR 9 rows × 5 tiles: [Normal | Defect 1 | GT 1 | Defect 2 | GT 2] — huge, crisp, 0.80 in/tile!
    # Let's compare: 9 rows × 5 tiles on 4.803 in width -> fig_h ~ 7.1 in (fits cleanly on 1 LNCS page!).
    # Every tile is ~0.78 in square, showing BOTH clean RGB AND GT overlay for Defect 1 and Defect 2!
    n_cols = 5  # Normal | Defect 1 | Defect 1 GT | Defect 2 | Defect 2 GT
    fig_w = 4.803
    tile_in = (fig_w * 0.82) / n_cols
    row_h = tile_in + 0.13
    fig_h = min(7.35, 0.36 + n_rows * row_h + 0.08)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    gs = gridspec.GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        left=0.16,
        right=0.98,
        top=1.0 - 0.30 / fig_h,
        bottom=0.02,
        wspace=0.06,
        hspace=0.28,
    )

    headers = (
        ["Normal (OK)", "Defect #1", "GT Mask #1", "Defect #2", "GT Mask #2"]
        if gt_style == "binary"
        else ["Normal (OK)", "Defect #1", "Defect #1 + GT", "Defect #2", "Defect #2 + GT"]
    )
    ds_colors = {"mvtec_ad": "#1f5fa8", "visa": "#1e7b45", "realiad": "#8b3a1e"}
    prev_ds: str | None = None
    row_axes_left: list[plt.Axes] = []

    for r_idx, (ds, cat, picked) in enumerate(resolved_rows):
        r_norm, r_d1, r_d2 = picked[0], picked[1], picked[2]
        tiles = [
            (r_norm["rgb_256"], "OK" if r_norm["view"] in ("single", "") else f"OK ({r_norm['view']})"),
            (r_d1["rgb_256"], r_d1["defect_type"] + ("" if r_d1["view"] in ("single", "") else f" ({r_d1['view']})")),
            (render_gt_panel(r_d1["rgb_256"], r_d1["gt_mask"], gt_style=gt_style), f"area {r_d1['mask_area_pct']:.1f}%"),
            (r_d2["rgb_256"], r_d2["defect_type"] + ("" if r_d2["view"] in ("single", "") else f" ({r_d2['view']})")),
            (render_gt_panel(r_d2["rgb_256"], r_d2["gt_mask"], gt_style=gt_style), f"area {r_d2['mask_area_pct']:.1f}%"),
        ]
        for c_idx, (img, lbl) in enumerate(tiles):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(lbl, fontsize=4.6, color="#333333", labelpad=1.4)
            for sp in ax.spines.values():
                sp.set_edgecolor(ds_colors.get(ds, "#666666") if c_idx == 0 else "#666666")
                sp.set_linewidth(0.75 if c_idx == 0 else 0.45)
            if r_idx == 0:
                ax.set_title(headers[c_idx], fontsize=5.6, fontweight="bold", pad=3.5)
            if c_idx == 0:
                row_axes_left.append(ax)

        pos0 = row_axes_left[-1].get_position()
        ds_short = DATASET_DISPLAY.get(ds, ds)
        fig.text(
            pos0.x0 - 0.012,
            0.5 * (pos0.y0 + pos0.y1),
            f"{ds_short}\n{cat.replace('_', ' ')}",
            ha="right",
            va="center",
            fontsize=5.5,
            fontweight="bold" if prev_ds != ds else "normal",
            color=ds_colors.get(ds, "#1a1a1a"),
            linespacing=1.18,
        )
        if prev_ds is not None and prev_ds != ds:
            p_above = row_axes_left[-2].get_position()
            p_below = pos0
            y_mid = 0.5 * (p_above.y0 + p_below.y1) - 0.004
            fig.add_artist(
                plt.Line2D([0.02, 0.98], [y_mid, y_mid], transform=fig.transFigure, color="#888888", linewidth=0.55, linestyle="--")
            )
        prev_ds = ds

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", dpi=300)
    fig.savefig(out_png, format="png", dpi=300)
    plt.close(fig)
    print(f"[fig] Saved {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KiB) & {out_png}")
    return used_records


def _collect_unique_records(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in recs:
        seen[(r["dataset"], r["category"], r["slot"])] = r
    return list(seen.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Springer LNCS qualitative PDF/PNG figures from the qualitative pool.")
    ap.add_argument("--inputs", nargs="+", required=True, help="Paths to .zip archives, .npz files, or directories")
    ap.add_argument(
        "--preset",
        choices=["paper_main", "paper_main_5col", "ablation", "normal_leakage", "dataset_overview", "all"],
        default="paper_main",
    )
    ap.add_argument("--cols", nargs="+", default=None, help="Explicit model columns to override preset")
    ap.add_argument("--selection", type=str, default=None, help="Optional selected_rows.json exported from gallery")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_ASSETS_DIR), help="Output directory when --out-pdf/--out-png omitted")
    ap.add_argument("--out-pdf", type=str, default=None)
    ap.add_argument("--out-png", type=str, default=None)
    ap.add_argument("--export-selected-bundle", type=str, default=None, help="Optional path to save a compact .npz bundle of all rendered rows")
    ap.add_argument("--cmap", type=str, default="turbo")
    ap.add_argument("--alpha", type=float, default=0.50)
    ap.add_argument("--gt-style", choices=["binary", "overlay"], default="binary", help="GT Mask style: pure B&W bitmask or RGB overlay")
    ap.add_argument("--gt-contour", action="store_true", help="Draw thin white GT contour on heatmap panels")
    args = ap.parse_args(argv)

    records = load_pool_records([Path(p) for p in args.inputs])
    if not records:
        raise SystemExit("No records loaded from inputs.")

    out_dir = Path(args.out_dir)
    custom_sel = None
    if args.selection:
        sel_doc = json.loads(Path(args.selection).read_text(encoding="utf-8"))
        custom_sel = sel_doc["rows"] if isinstance(sel_doc, dict) and "rows" in sel_doc else sel_doc

    presets_to_run = (
        ["dataset_overview", "paper_main", "paper_main_5col", "ablation"]
        if args.preset == "all"
        else [args.preset]
    )

    all_used_records: list[dict[str, Any]] = []

    for preset in presets_to_run:
        if preset == "dataset_overview":
            out_pdf = Path(args.out_pdf) if (args.out_pdf and len(presets_to_run) == 1) else (out_dir / "fig_paper_dataset_overview.pdf")
            out_png = Path(args.out_png) if (args.out_png and len(presets_to_run) == 1) else (out_dir / "fig_paper_dataset_overview.png")
            used = build_dataset_overview_figure(records, out_pdf, out_png, gt_style=args.gt_style)
            all_used_records.extend(used)
            continue

        spec = PRESET_SPECS[preset]
        if isinstance(custom_sel, dict) and preset in custom_sel:
            wanted = custom_sel[preset]
        elif isinstance(custom_sel, list) and len(presets_to_run) == 1:
            wanted = custom_sel
        else:
            wanted = spec["selection"]

        rows = resolve_rows(records, wanted)
        model_cols = list(args.cols) if (args.cols and len(presets_to_run) == 1) else list(spec["cols"])
        stem = spec["stem"]
        out_pdf = Path(args.out_pdf) if (args.out_pdf and len(presets_to_run) == 1) else (out_dir / f"{stem}.pdf")
        out_png = Path(args.out_png) if (args.out_png and len(presets_to_run) == 1) else (out_dir / f"{stem}.png")

        build_heatmap_figure(
            rows,
            model_cols,
            out_pdf,
            out_png,
            cmap_name=args.cmap,
            alpha=args.alpha,
            gt_style=args.gt_style,
            gt_contour=args.gt_contour,
        )
        all_used_records.extend(r for r, _ in rows)

    if args.export_selected_bundle:
        unique = _collect_unique_records(all_used_records)
        bundle_path = save_pool_bundle(unique, Path(args.export_selected_bundle))
        print(f"[bundle] Saved compact selected bundle: {bundle_path} ({len(unique)} rows, {bundle_path.stat().st_size / (1024 * 1024):.2f} MiB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
