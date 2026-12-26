"""Pure-CPU gallery & interactive HTML selector for the LASQ-AD Qualitative Pool.

Reads one or more Kaggle output .zip archives (qualitative_pool_*.zip) or directories
containing bundles/*.npz (also backward-compatible with commit 36188ea's *_selected.npz),
renders per-class contact sheets & individual row strips, and generates an interactive
HTML browser (`outputs/qualitative_gallery/index.html`) to filter by dataset / pillar /
slot and export `selected_rows.json` in 1 click for `scripts/build_fig_qualitative.py`.

Usage:
    python scripts/build_qualitative_gallery.py --inputs ../qualitative_pool_all.zip
    python scripts/build_qualitative_gallery.py --inputs assets/heatmaps/bundles/paper_qualitative_selected.npz
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import html
import io
import json
import logging
import math
from pathlib import Path
from typing import Any
import zipfile

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors, gridspec  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "outputs" / "qualitative_gallery"

DATASET_ORDER = {"mvtec_ad": 0, "visa": 1, "realiad": 2}
DATASET_DISPLAY = {"mvtec_ad": "MVTec AD", "visa": "VisA", "realiad": "Real-IAD"}
SLOT_ORDER = {
    "best_1": 0,
    "best_2": 1,
    "best_3": 2,
    "contrast_ablation": 3,
    "contrast_int8": 4,
    "worst_1": 5,
    "worst_2": 6,
    "normal": 7,
}
SLOT_LABELS = {
    "best_1": "Best #1",
    "best_2": "Best #2",
    "best_3": "Best #3",
    "contrast_ablation": "Ablation Win",
    "contrast_int8": "INT8 Recovery",
    "worst_1": "Failure #1",
    "worst_2": "Failure #2",
    "normal": "Normal (OK)",
}

MODEL_DISPLAY: dict[str, str] = {
    "pca_fp16": "PCA-FP16\n(full)",
    "comp_int8": "Comp-INT8\n(256 KiB)",
    "lasq_ad": "LASQ-AD ★\n(64 KiB)",
    "comp_ldct_rtn4": "Comp-LDCT-RTN4\n(64 KiB)",
    "comp_rtn4": "Comp-RTN4\n(64 KiB)",
    "pca_ldct_gptq4": "PCA-LDCT-GPTQ4\n(64 KiB)",
    "patchcore_edge": "PatchCore-Edge\n(6.2 MiB, L2)",
    "subspacead_g": "SubspaceAD-G\n(ViT-g, 5.9 MiB)",
}
MODEL_ORDER: tuple[str, ...] = (
    "pca_fp16",
    "comp_int8",
    "lasq_ad",
    "comp_ldct_rtn4",
    "comp_rtn4",
    "pca_ldct_gptq4",
    "patchcore_edge",
    "subspacead_g",
)

INK, INK2, BORDER, SURFACE = "#181818", "#555555", "#d8d8d8", "#ffffff"
plt.rcParams.update({
    "font.family": ["DejaVu Sans", "Segoe UI", "sans-serif"],
    "font.size": 8.5,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})


def make_gt_overlay(rgb_256: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """Highlight binary GT defect mask + crisp yellow border over dimmed RGB."""
    rgb = np.asarray(rgb_256, dtype=np.float32) / 255.0
    mask = np.asarray(gt_mask, dtype=bool)
    if not mask.any():
        return rgb
    bg = rgb * 0.58
    dilated = ndimage.binary_dilation(mask, iterations=2)
    border = dilated & (~mask)
    out = bg.copy()
    fill_color = np.array([1.0, 0.20, 0.26], dtype=np.float32)
    edge_color = np.array([1.0, 0.92, 0.22], dtype=np.float32)
    out[mask] = 0.35 * rgb[mask] + 0.65 * fill_color
    out[border] = edge_color
    return np.clip(out, 0.0, 1.0)


def shared_color_limits(ref_map: np.ndarray, *, is_normal: bool = False) -> tuple[float, float]:
    """Compute fair (vmin, vmax) anchored to PCA-FP16 normalized by expected normal score."""
    if is_normal:
        # On normal images, fix scale to [0.5x, 4.0x] expected normal score so leakage pops out clearly
        return 0.5, 4.0
    arr = np.asarray(ref_map, dtype=np.float64)
    vmin = float(np.percentile(arr, 2.0))
    vmax = float(np.percentile(arr, 99.5))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.nanmin(arr)), float(np.nanmax(arr))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            return 0.0, 1.0
    return vmin, vmax


def own_color_limits(hmap: np.ndarray, *, is_normal: bool = False) -> tuple[float, float]:
    """Fair scale for L2-distance baselines (PatchCore-Edge) whose dynamic range differs from L2^2."""
    if is_normal:
        return 0.5, 2.5
    arr = np.asarray(hmap, dtype=np.float64)
    vmin = float(np.percentile(arr, 2.0))
    vmax = float(np.percentile(arr, 99.5))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return 0.0, 1.0
    return vmin, vmax


def _read_npz_object(z: np.lib.npyio.NpzFile) -> list[dict[str, Any]]:
    """Load records from either new qualitative_pool .npz OR legacy commit-36188ea .npz."""
    files = set(z.files)
    recs: list[dict[str, Any]] = []

    if "model_keys" in files:
        # New multi-model qualitative_pool format
        n = int(len(z["categories"]))
        mkeys = [str(x) for x in z["model_keys"]]
        for i in range(n):
            maps: dict[str, np.ndarray] = {}
            aupro5: dict[str, float] = {}
            pixel_ap: dict[str, float] = {}
            scores: dict[str, float] = {}
            kib: dict[str, float] = {}
            nb: dict[str, float] = {}
            for mk in mkeys:
                nb_v = float(z[f"norm_baseline_{mk}"][i])
                if not math.isfinite(nb_v):
                    continue
                raw_m = z[f"maps_{mk}"][i].astype(np.float32)
                if not np.isfinite(raw_m).any():
                    continue
                nb[mk] = nb_v
                maps[mk] = raw_m / max(nb_v, 1e-12)
                aupro5[mk] = float(z[f"aupro5_{mk}"][i])
                pixel_ap[mk] = float(z[f"pixel_ap_{mk}"][i])
                scores[mk] = float(z[f"scores_{mk}"][i])
                kib[mk] = float(z[f"kib_{mk}"][i])
            gt = z["gt_masks"][i].astype(bool)
            recs.append({
                "dataset": str(z["datasets"][i]),
                "category": str(z["categories"][i]),
                "slot": str(z["slots"][i]),
                "class_role": str(z["roles"][i]),
                "rel_path": str(z["rel_paths"][i]),
                "defect_type": str(z["defect_types"][i]),
                "view": str(z["views"][i]),
                "is_normal": bool(z["is_normal"][i]),
                "mask_area_pct": float(gt.mean() * 100.0),
                "rgb_256": z["rgb_256"][i].astype(np.uint8),
                "gt_mask": gt,
                "maps": maps,
                "aupro5": aupro5,
                "pixel_ap": pixel_ap,
                "scores": scores,
                "kib": kib,
                "norm_baseline": nb,
            })
        return recs

    # Backward compatibility with friend's commit 36188ea (*_selected.npz)
    n = int(len(z["categories"]))
    has_norm = "norm_baseline_fp16" in files and "norm_baseline_gptq4" in files
    for i in range(n):
        mode = str(z["selection_modes"][i])
        slot = "worst_1" if mode == "worst" else "best_1"
        nb_fp = float(z["norm_baseline_fp16"][i]) if has_norm else 1.0
        nb_gp = float(z["norm_baseline_gptq4"][i]) if has_norm else 1.0
        gt = z["gt_masks"][i].astype(bool)
        recs.append({
            "dataset": str(z["datasets"][i]),
            "category": str(z["categories"][i]),
            "slot": slot,
            "class_role": "failure" if mode == "worst" else "best",
            "rel_path": str(z["rel_paths"][i]),
            "defect_type": str(z["defect_types"][i]),
            "view": "single",
            "is_normal": False,
            "mask_area_pct": float(gt.mean() * 100.0),
            "rgb_256": z["rgb_256"][i].astype(np.uint8),
            "gt_mask": gt,
            "maps": {
                "pca_fp16": z["maps_fp16"][i].astype(np.float32) / max(nb_fp, 1e-12),
                "lasq_ad": z["maps_gptq4"][i].astype(np.float32) / max(nb_gp, 1e-12),
            },
            "aupro5": {
                "pca_fp16": float(z["img_aupro5_fp16"][i]),
                "lasq_ad": float(z["img_aupro5_gptq4"][i]),
            },
            "pixel_ap": {
                "pca_fp16": float(z["img_pixel_ap_fp16"][i]),
                "lasq_ad": float(z["img_pixel_ap_gptq4"][i]),
            },
            "scores": {
                "pca_fp16": float(z["img_scores_fp16"][i]),
                "lasq_ad": float(z["img_scores_gptq4"][i]),
            },
            "kib": {
                "pca_fp16": float(z["kib_fp16"][i]),
                "lasq_ad": float(z["kib_gptq4"][i]),
            },
            "norm_baseline": {"pca_fp16": nb_fp, "lasq_ad": nb_gp},
        })
    return recs


def load_pool_records(inputs: list[Path]) -> list[dict[str, Any]]:
    """Load and merge all records from .zip files, .npz files, or directories."""
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _ingest(recs: list[dict[str, Any]]) -> None:
        for r in recs:
            key = (r["dataset"], r["category"], r["slot"])
            # Prefer record with MORE models if both legacy & new pools are supplied
            if key not in merged or len(r["maps"]) >= len(merged[key]["maps"]):
                merged[key] = r

    for inp in inputs:
        if inp.is_file() and inp.suffix.lower() == ".zip":
            with zipfile.ZipFile(inp, "r") as zf:
                for member in sorted(zf.namelist()):
                    if member.endswith(".npz"):
                        with np.load(io.BytesIO(zf.read(member)), allow_pickle=False) as z:
                            _ingest(_read_npz_object(z))
        elif inp.is_file() and inp.suffix.lower() == ".npz":
            with np.load(inp, allow_pickle=False) as z:
                _ingest(_read_npz_object(z))
        elif inp.is_dir():
            for p in sorted(inp.rglob("*.npz")):
                with np.load(p, allow_pickle=False) as z:
                    _ingest(_read_npz_object(z))
        else:
            print(f"[warn] Skipping missing input: {inp}")

    records = list(merged.values())
    records.sort(key=lambda r: (
        DATASET_ORDER.get(r["dataset"], 99),
        r["category"],
        SLOT_ORDER.get(r["slot"], 99),
    ))
    return records


def save_pool_bundle(records: list[dict[str, Any]], out_npz: Path) -> Path:
    """Save a compact subset of loaded pool records into a single compressed .npz bundle.

    Maps in loaded records are already normalized by ``norm_baseline``; we store them as
    ``float16`` with ``norm_baseline = 1.0`` (or ``NaN`` when a model is absent for a row)
    so ``load_pool_records`` round-trips them losslessly within float16 precision.
    """
    if not records:
        raise ValueError("Cannot save an empty qualitative bundle.")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    present_models = [mk for mk in MODEL_ORDER if any(mk in r["maps"] for r in records)]
    for r in records:
        for mk in r["maps"]:
            if mk not in present_models:
                present_models.append(mk)

    h, w = records[0]["rgb_256"].shape[:2]
    payload: dict[str, Any] = {
        "model_keys": np.asarray(present_models, dtype="<U32"),
        "datasets": np.asarray([r["dataset"] for r in records], dtype="<U32"),
        "categories": np.asarray([r["category"] for r in records], dtype="<U64"),
        "slots": np.asarray([r["slot"] for r in records], dtype="<U32"),
        "roles": np.asarray([r["class_role"] for r in records], dtype="<U32"),
        "rel_paths": np.asarray([r["rel_path"] for r in records], dtype="<U256"),
        "defect_types": np.asarray([r["defect_type"] for r in records], dtype="<U64"),
        "views": np.asarray([r["view"] for r in records], dtype="<U32"),
        "is_normal": np.asarray([bool(r["is_normal"]) for r in records], dtype=bool),
        "rgb_256": np.stack([r["rgb_256"].astype(np.uint8) for r in records], axis=0),
        "gt_masks": np.stack([r["gt_mask"].astype(np.uint8) for r in records], axis=0),
    }

    for mk in present_models:
        maps_arr = np.full((len(records), h, w), np.nan, dtype=np.float16)
        aupro5_arr = np.full(len(records), np.nan, dtype=np.float32)
        ap_arr = np.full(len(records), np.nan, dtype=np.float32)
        score_arr = np.full(len(records), np.nan, dtype=np.float32)
        kib_arr = np.full(len(records), np.nan, dtype=np.float32)
        nb_arr = np.full(len(records), np.nan, dtype=np.float32)
        for i, r in enumerate(records):
            if mk not in r["maps"]:
                continue
            maps_arr[i] = np.asarray(r["maps"][mk], dtype=np.float16)
            aupro5_arr[i] = float(r["aupro5"].get(mk, float("nan")))
            ap_arr[i] = float(r["pixel_ap"].get(mk, float("nan")))
            score_raw = float(r["scores"].get(mk, float("nan")))
            nb_raw = float(r["norm_baseline"].get(mk, 1.0))
            score_arr[i] = score_raw / max(nb_raw, 1e-12) if not math.isnan(score_raw) else float("nan")
            kib_arr[i] = float(r["kib"].get(mk, float("nan")))
            nb_arr[i] = 1.0  # maps and scores are already normalized by expected normal score
        payload[f"maps_{mk}"] = maps_arr
        payload[f"aupro5_{mk}"] = aupro5_arr
        payload[f"pixel_ap_{mk}"] = ap_arr
        payload[f"scores_{mk}"] = score_arr
        payload[f"kib_{mk}"] = kib_arr
        payload[f"norm_baseline_{mk}"] = nb_arr

    np.savez_compressed(out_npz, **payload)
    return out_npz


def _format_cell_caption(rec: dict[str, Any], mk: str) -> str:
    if rec["is_normal"]:
        ratio = rec["scores"][mk] / max(rec["norm_baseline"][mk], 1e-12)
        return f"{rec['kib'][mk]:.0f} KiB · max/E={ratio:.1f}×"
    pro = rec["aupro5"].get(mk, float("nan"))
    ap = rec["pixel_ap"].get(mk, float("nan"))
    pro_s = f"{pro:.1f}" if not math.isnan(pro) else "--"
    ap_s = f"{ap:.1f}" if not math.isnan(ap) else "--"
    return f"PRO {pro_s} · AP {ap_s}"


def render_rows_sheet(
    records: list[dict[str, Any]],
    out_png: Path,
    *,
    title: str,
    model_cols: list[str],
    cmap_name: str = "turbo",
    alpha: float = 0.50,
    dpi: int = 180,
) -> None:
    if not records:
        return
    n_rows = len(records)
    n_model = len(model_cols)
    n_img_cols = 2 + n_model  # Input + GT + models

    cell_in = 1.65
    header_in = 0.65
    bottom_in = 0.22
    fig_w = 1.15 + n_img_cols * cell_in + 0.35
    fig_h = header_in + n_rows * (cell_in + 0.25) + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)

    gs = gridspec.GridSpec(
        n_rows,
        n_img_cols + 1,
        figure=fig,
        top=1.0 - header_in / fig_h,
        bottom=bottom_in / fig_h,
        left=0.95 / fig_w,
        right=1.0 - 0.35 / fig_w,
        width_ratios=[1.0] * n_img_cols + [0.08],
        wspace=0.06,
        hspace=0.26,
    )

    cmap_obj = plt.get_cmap(cmap_name)
    col_headers = ["Input", "GT Mask"] + [MODEL_DISPLAY.get(m, m) for m in model_cols]

    for r_idx, rec in enumerate(records):
        ref_key = "pca_fp16" if "pca_fp16" in rec["maps"] else next(iter(rec["maps"]))
        vmin, vmax = shared_color_limits(rec["maps"][ref_key], is_normal=rec["is_normal"])
        shared_norm = colors.Normalize(vmin=vmin, vmax=vmax)
        gt_vis = make_gt_overlay(rec["rgb_256"], rec["gt_mask"])

        slot_lbl = SLOT_LABELS.get(rec["slot"], rec["slot"])
        view_s = f" [{rec['view']}]" if rec["view"] not in ("single", "") else ""
        row_lbl = f"{slot_lbl}\n{rec['defect_type']}{view_s}"

        # Col 0: Input
        ax0 = fig.add_subplot(gs[r_idx, 0])
        ax0.imshow(rec["rgb_256"])
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(row_lbl, fontsize=7.6, fontweight="bold", labelpad=5)
        ax0.set_xlabel(Path(rec["rel_path"]).name[:22], fontsize=6.6, color=INK2, labelpad=2)

        # Col 1: GT Mask overlay
        ax1 = fig.add_subplot(gs[r_idx, 1])
        ax1.imshow(gt_vis)
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_xlabel("normal (0%)" if rec["is_normal"] else f"area {rec['mask_area_pct']:.2f}%", fontsize=6.8, color=INK2, labelpad=2)

        if r_idx == 0:
            ax0.set_title(col_headers[0], fontsize=8.0, fontweight="bold", pad=5)
            ax1.set_title(col_headers[1], fontsize=8.0, fontweight="bold", pad=5)

        for c_off, mk in enumerate(model_cols):
            ax = fig.add_subplot(gs[r_idx, 2 + c_off])
            if mk in rec["maps"]:
                hmap = rec["maps"][mk]
                norm_use = (
                    colors.Normalize(*own_color_limits(hmap, is_normal=rec["is_normal"]))
                    if mk == "patchcore_edge"
                    else shared_norm
                )
                ax.imshow(rec["rgb_256"])
                ax.imshow(hmap, cmap=cmap_obj, norm=norm_use, alpha=alpha, interpolation="bilinear")
                ax.set_xlabel(_format_cell_caption(rec, mk), fontsize=6.8, color=INK2, labelpad=2)
            else:
                ax.set_facecolor("#f4f4f4")
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=8, color="#999999", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#1f5fa8" if mk == "lasq_ad" else ("#1e7b45" if mk == "comp_int8" else BORDER))
                sp.set_linewidth(1.3 if mk in ("lasq_ad", "comp_int8") else 0.7)
            if r_idx == 0:
                ax.set_title(col_headers[2 + c_off], fontsize=7.6, fontweight="bold", pad=5)

        cax = fig.add_subplot(gs[r_idx, n_img_cols])
        sm = plt.cm.ScalarMappable(norm=shared_norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.ax.tick_params(labelsize=6.5, colors=INK2, length=2)
        cbar.set_ticks([vmin, 0.5 * (vmin + vmax), vmax])
        cbar.set_ticklabels([f"{vmin:.1f}×", f"{0.5 * (vmin + vmax):.1f}×", f"{vmax:.1f}×"])

    fig.text(0.95 / fig_w, 1.0 - 0.14 / fig_h, title, ha="left", va="top", fontsize=10.5, fontweight="bold", color=INK)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_interactive_html(entries: list[dict[str, Any]], out_html: Path) -> None:
    """Generate a self-contained HTML selection browser with filters & 1-click JSON export."""
    data_json = json.dumps(entries, ensure_ascii=False)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>LASQ-AD — Qualitative Pool Browser</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f6f7f9; color: #1a1a1a; }}
  header {{ position: sticky; top: 0; z-index: 20; background: #111827; color: #fff; padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; box-shadow: 0 2px 8px rgba(0,0,0,.18); }}
  header h1 {{ margin: 0; font-size: 16px; font-weight: 700; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  select, input, button {{ padding: 6px 10px; border-radius: 6px; border: 1px solid #374151; font-size: 13px; }}
  select, input {{ background: #1f2937; color: #fff; }}
  button {{ background: #2563eb; color: #fff; border: none; cursor: pointer; font-weight: 600; }}
  button.secondary {{ background: #374151; }}
  button:hover {{ filter: brightness(1.08); }}
  .stats {{ padding: 10px 20px; font-size: 13px; color: #4b5563; background: #fff; border-bottom: 1px solid #e5e7eb; }}
  .grid {{ padding: 16px 20px; display: flex; flex-direction: column; gap: 14px; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 12px 14px; box-shadow: 0 1px 3px rgba(0,0,0,.05); }}
  .card.selected {{ border: 2px solid #2563eb; background: #eff6ff; }}
  .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .badge {{ font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; background: #e5e7eb; color: #111; }}
  .b-best {{ background: #dcfce7; color: #166534; }}
  .b-worst {{ background: #fee2e2; color: #991b1b; }}
  .b-ablation {{ background: #fef3c7; color: #92400e; }}
  .b-int8 {{ background: #dbeafe; color: #1e40af; }}
  .b-normal {{ background: #f3f4f6; color: #374151; }}
  .b-subg {{ background: #f3e8ff; color: #6b21a8; }}
  .metrics {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: #374151; }}
  .card img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid #e5e7eb; display: block; }}
  label.pick {{ display: inline-flex; align-items: center; gap: 6px; cursor: pointer; font-weight: 700; font-size: 13px; color: #1d4ed8; }}
  #modal {{ display:none; position:fixed; inset:0; background:rgba(0,0,0,.55); z-index:40; align-items:center; justify-content:center; }}
  #modal .box {{ background:#fff; padding:18px; border-radius:10px; width:min(760px,92vw); max-height:85vh; display:flex; flex-direction:column; gap:10px; }}
  #modal textarea {{ width:100%; height:360px; font-family: ui-monospace, Consolas, monospace; font-size:12px; padding:10px; border:1px solid #d1d5db; border-radius:6px; }}
</style>
</head>
<body>
<header>
  <h1>LASQ-AD — Qualitative Pool Browser</h1>
  <div class="controls">
    <select id="fDs">
      <option value="all">All Datasets</option>
      <option value="mvtec_ad">MVTec AD</option>
      <option value="visa">VisA</option>
      <option value="realiad">Real-IAD</option>
    </select>
    <select id="fSlot">
      <option value="all">All Slots (8/class)</option>
      <option value="best">Best (#1–#3)</option>
      <option value="worst">Failure (#1–#2)</option>
      <option value="contrast_ablation">Ablation Win (LASQ vs RTN4/TOP4)</option>
      <option value="contrast_int8">INT8 Recovery (INT8 vs LASQ)</option>
      <option value="normal">Normal (OK)</option>
    </select>
    <select id="fSubg">
      <option value="all">SubspaceAD-G: All</option>
      <option value="yes">Only with SubspaceAD-G</option>
    </select>
    <input id="fSearch" type="text" placeholder="Filter class / defect..." />
    <button onclick="exportSelected()">Export selected_rows.json (<span id="selCount">0</span>)</button>
    <button class="secondary" onclick="clearSel()">Clear</button>
  </div>
</header>
<div class="stats" id="stats"></div>
<div class="grid" id="grid"></div>
<div id="modal" onclick="if(event.target===this)this.style.display='none'">
  <div class="box">
    <strong>Save this JSON to <code>assets/heatmaps/selected_rows.json</code> and run <code>python scripts/build_fig_qualitative.py --selection assets/heatmaps/selected_rows.json</code></strong>
    <textarea id="jsonOut"></textarea>
    <div style="display:flex;gap:8px;justify-content:flex-end;">
      <button onclick="copyOut()">Copy JSON</button>
      <button class="secondary" onclick="document.getElementById('modal').style.display='none'">Close</button>
    </div>
  </div>
</div>
<script>
const ITEMS = {data_json};
const SELECTED = new Set();

function slotClass(s) {{
  if (s.startsWith('best')) return 'b-best';
  if (s.startsWith('worst')) return 'b-worst';
  if (s === 'contrast_ablation') return 'b-ablation';
  if (s === 'contrast_int8') return 'b-int8';
  return 'b-normal';
}}

function render() {{
  const ds = document.getElementById('fDs').value;
  const sl = document.getElementById('fSlot').value;
  const sg = document.getElementById('fSubg').value;
  const q = document.getElementById('fSearch').value.trim().toLowerCase();
  const filtered = ITEMS.filter(it => {{
    if (ds !== 'all' && it.dataset !== ds) return false;
    if (sl === 'best' && !it.slot.startsWith('best')) return false;
    else if (sl === 'worst' && !it.slot.startsWith('worst')) return false;
    else if (sl !== 'all' && sl !== 'best' && sl !== 'worst' && it.slot !== sl) return false;
    if (sg === 'yes' && !it.has_subg) return false;
    if (q && !(it.category.toLowerCase().includes(q) || it.defect_type.toLowerCase().includes(q) || it.class_role.toLowerCase().includes(q))) return false;
    return true;
  }});
  document.getElementById('stats').textContent = `Showing ${{filtered.length}} / ${{ITEMS.length}} candidate rows across ${{new Set(filtered.map(x => x.dataset + '/' + x.category)).size}} classes.`;
  document.getElementById('selCount').textContent = SELECTED.size;

  const grid = document.getElementById('grid');
  grid.innerHTML = filtered.map(it => {{
    const checked = SELECTED.has(it.id) ? 'checked' : '';
    const selCls = SELECTED.has(it.id) ? 'selected' : '';
    const subgBadge = it.has_subg ? `<span class="badge b-subg">+SubspaceAD-G</span>` : '';
    return `<div class="card ${{selCls}}" id="card_${{it.id}}">
      <div class="card-head">
        <div class="badges">
          <label class="pick"><input type="checkbox" ${{checked}} onchange="toggleSel('${{it.id}}', this.checked)" /> Chọn cho Paper</label>
          <span class="badge">${{it.ds_display}} / <b>${{it.category}}</b></span>
          <span class="badge ${{slotClass(it.slot)}}">${{it.slot_label}}</span>
          <span class="badge">role: ${{it.class_role}}</span>
          <span class="badge">defect: ${{it.defect_type}} (${{it.mask_area_pct}}%)</span>
          ${{subgBadge}}
          <a href="${{it.class_sheet}}" target="_blank" style="font-size:12px;">[Full 8-row class sheet]</a>
        </div>
        <div class="metrics">${{it.metric_summary}}</div>
      </div>
      <img loading="lazy" src="${{it.row_img}}" alt="${{it.id}}" />
    </div>`;
  }}).join('');
}}

function toggleSel(id, on) {{
  if (on) SELECTED.add(id); else SELECTED.delete(id);
  document.getElementById('selCount').textContent = SELECTED.size;
  const el = document.getElementById('card_' + id);
  if (el) el.classList.toggle('selected', on);
}}
function clearSel() {{ SELECTED.clear(); render(); }}
function exportSelected() {{
  const picked = ITEMS.filter(it => SELECTED.has(it.id)).map(it => ({{
    dataset: it.dataset,
    category: it.category,
    slot: it.slot,
    group: it.slot.startsWith('worst') ? 'failure' : (it.slot === 'contrast_int8' ? 'limitation' : 'success'),
    label: `${{it.category}} (${{it.defect_type}})`,
  }}));
  document.getElementById('jsonOut').value = JSON.stringify({{ rows: picked }}, null, 2);
  document.getElementById('modal').style.display = 'flex';
}}
function copyOut() {{
  const ta = document.getElementById('jsonOut');
  ta.select();
  navigator.clipboard.writeText(ta.value);
}}
['fDs','fSlot','fSubg'].forEach(id => document.getElementById(id).addEventListener('change', render));
document.getElementById('fSearch').addEventListener('input', render);
render();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build visual contact sheets and HTML gallery from Kaggle qualitative pool.")
    ap.add_argument("--inputs", nargs="+", required=True, help="Paths to .zip archives, .npz bundles, or directories")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--cmap", type=str, default="turbo")
    ap.add_argument("--alpha", type=float, default=0.50)
    ap.add_argument("--dpi", type=int, default=160)
    args = ap.parse_args(argv)

    records = load_pool_records([Path(p) for p in args.inputs])
    if not records:
        raise SystemExit("No records found in supplied inputs.")

    out_dir = Path(args.out_dir)
    per_class_dir = out_dir / "per_class"
    rows_dir = out_dir / "rows"
    per_class_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)

    # Group by (dataset, category)
    by_class: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_class[(r["dataset"], r["category"])].append(r)

    html_entries: list[dict[str, Any]] = []
    for (ds, cat), crecs in sorted(by_class.items(), key=lambda kv: (DATASET_ORDER.get(kv[0][0], 99), kv[0][1])):
        present_models = [m for m in MODEL_ORDER if any(m in r["maps"] for r in crecs)]
        sheet_rel = f"per_class/{ds}__{cat}.png"
        render_rows_sheet(
            crecs,
            out_dir / sheet_rel,
            title=f"{DATASET_DISPLAY.get(ds, ds)} — {cat} (role: {crecs[0]['class_role']} · {len(crecs)} candidates)",
            model_cols=present_models,
            cmap_name=args.cmap,
            alpha=args.alpha,
            dpi=args.dpi,
        )
        for rec in crecs:
            rid = f"{ds}__{cat}__{rec['slot']}"
            row_rel = f"rows/{rid}.png"
            render_rows_sheet(
                [rec],
                out_dir / row_rel,
                title=f"{DATASET_DISPLAY.get(ds, ds)} / {cat} — {SLOT_LABELS.get(rec['slot'], rec['slot'])} ({rec['defect_type']})",
                model_cols=present_models,
                cmap_name=args.cmap,
                alpha=args.alpha,
                dpi=args.dpi,
            )
            ms_parts = []
            for mk, tag in [("lasq_ad", "LASQ"), ("comp_int8", "INT8"), ("pca_fp16", "FP16"), ("comp_rtn4", "RTN4"), ("pca_ldct_gptq4", "TOP4"), ("patchcore_edge", "PCE"), ("subspacead_g", "SubG")]:
                if mk in rec["aupro5"] and not math.isnan(rec["aupro5"][mk]):
                    ms_parts.append(f"{tag}:{rec['aupro5'][mk]:.1f}")
            html_entries.append({
                "id": rid,
                "dataset": ds,
                "ds_display": DATASET_DISPLAY.get(ds, ds),
                "category": cat,
                "slot": rec["slot"],
                "slot_label": SLOT_LABELS.get(rec["slot"], rec["slot"]),
                "class_role": rec["class_role"],
                "defect_type": rec["defect_type"],
                "mask_area_pct": round(rec["mask_area_pct"], 2),
                "has_subg": "subspacead_g" in rec["maps"],
                "metric_summary": html.escape(" | ".join(ms_parts) if ms_parts else "Normal reference"),
                "row_img": row_rel,
                "class_sheet": sheet_rel,
            })

    index_html = out_dir / "index.html"
    write_interactive_html(html_entries, index_html)
    print(f"[gallery] Rendered {len(by_class)} class sheets + {len(html_entries)} row strips -> {index_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
