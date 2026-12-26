"""Pure-CPU renderer for qualitative 256x256 anomaly heatmaps.

Reads lightweight bundles from ``assets/heatmaps/bundles/*.npz`` (produced by
``experiments/extract_heatmaps.py`` locally or on Google Colab) and renders unified
publication figures using a shared per-image color scale anchored to ``PCA-FP16``.

Outputs under ``assets/heatmaps/`` (separate from ``results/`` so CI gates stay untouched):
  - ``fig_qualitative_main.png`` (add ``--svg`` for SVG)
  - ``fig_qualitative_failures.png`` (add ``--svg`` for SVG)
  - ``panels/<dataset>_<category>.png``
  - ``metadata.json``
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors, gridspec  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

INK, INK2, BORDER, SURFACE = "#191919", "#555555", "#dddddd", "#ffffff"
DATASET_DISPLAY = {
    "mvtec_ad": "MVTec AD",
    "visa": "VisA",
    "realiad": "Real-IAD",
}
DATASET_ORDER = {"mvtec_ad": 0, "visa": 1, "realiad": 2}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 9.5,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "svg.hashsalt": "sc203-heatmaps",
    "svg.fonttype": "none",
})


def shared_color_limits(
    map_fp16: np.ndarray,
    *,
    lo_pct: float = 2.0,
    hi_pct: float = 99.5,
) -> tuple[float, float]:
    """Compute shared (vmin, vmax) strictly from the uncompressed PCA-FP16 reference."""
    arr = np.asarray(map_fp16, dtype=np.float64)
    vmin = float(np.percentile(arr, lo_pct))
    vmax = float(np.percentile(arr, hi_pct))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            return 0.0, 1.0
    return vmin, vmax


def make_gt_overlay(rgb_256: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """Highlight binary ground-truth defect mask + 1px contour on top of dimmed RGB."""
    rgb = np.asarray(rgb_256, dtype=np.float32) / 255.0
    mask = np.asarray(gt_mask, dtype=bool)
    bg = rgb * 0.55
    dilated = ndimage.binary_dilation(mask, iterations=2)
    border = dilated & (~mask)

    out = bg.copy()
    fill_color = np.array([1.0, 0.22, 0.28], dtype=np.float32)
    edge_color = np.array([1.0, 0.92, 0.25], dtype=np.float32)
    out[mask] = 0.35 * rgb[mask] + 0.65 * fill_color
    out[border] = edge_color
    return np.clip(out, 0.0, 1.0)


def default_bundles(out_dir: Path) -> list[Path]:
    """The 2-model bundles under out_dir/bundles (the multi-model bundle is for build_fig_qualitative.py)."""
    found = []
    for path in sorted((out_dir / "bundles").glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            if "selection_modes" in z.files:
                found.append(path)
    return found


def load_bundles(bundle_paths: list[Path]) -> list[dict[str, Any]]:
    """Load and merge records from one or more .npz bundles, deduplicated and ordered."""
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in bundle_paths:
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as z:
            n = int(len(z["categories"]))
            has_norm = "norm_baseline_fp16" in z.files and "norm_baseline_gptq4" in z.files
            for i in range(n):
                ds = str(z["datasets"][i])
                cat = str(z["categories"][i])
                mode = str(z["selection_modes"][i])
                nb_fp16 = float(z["norm_baseline_fp16"][i]) if has_norm else 1.0
                nb_gptq4 = float(z["norm_baseline_gptq4"][i]) if has_norm else 1.0
                rec = {
                    "dataset": ds,
                    "category": cat,
                    "selection_mode": mode,
                    "rel_path": str(z["rel_paths"][i]),
                    "defect_type": str(z["defect_types"][i]),
                    "rgb_256": z["rgb_256"][i],
                    "gt_mask": z["gt_masks"][i].astype(bool),
                    "map_fp16": (z["maps_fp16"][i].astype(np.float32) / max(nb_fp16, 1e-12)),
                    "map_gptq4": (z["maps_gptq4"][i].astype(np.float32) / max(nb_gptq4, 1e-12)),
                    "img_score_fp16": float(z["img_scores_fp16"][i]),
                    "img_score_gptq4": float(z["img_scores_gptq4"][i]),
                    "img_aupro5_fp16": float(z["img_aupro5_fp16"][i]),
                    "img_aupro5_gptq4": float(z["img_aupro5_gptq4"][i]),
                    "img_pixel_ap_fp16": float(z["img_pixel_ap_fp16"][i]),
                    "img_pixel_ap_gptq4": float(z["img_pixel_ap_gptq4"][i]),
                    "kib_fp16": float(z["kib_fp16"][i]),
                    "kib_gptq4": float(z["kib_gptq4"][i]),
                    "norm_baseline_fp16": nb_fp16,
                    "norm_baseline_gptq4": nb_gptq4,
                }
                merged[(ds, cat, mode)] = rec

    records = list(merged.values())
    records.sort(key=lambda r: (
        DATASET_ORDER.get(r["dataset"], 99),
        0 if r["selection_mode"] != "worst" else 1,
        -r["img_aupro5_gptq4"],
        r["category"],
    ))
    return records


def _save_figure(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(f"{out_base}.svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def render_grid(
    records: list[dict[str, Any]],
    out_base: Path,
    *,
    title: str,
    subtitle: str,
    cmap_name: str = "turbo",
    alpha: float = 0.50,
    save_svg: bool = True,
) -> list[dict[str, Any]]:
    """Render a 4-column qualitative grid with shared per-row color scaling."""
    if not records:
        return []

    n_rows = len(records)
    header_in = 0.85
    bottom_in = 0.30
    row_in = 2.30
    fig_h = header_in + row_in * n_rows + bottom_in
    top_frac = 1.0 - header_in / fig_h
    bot_frac = bottom_in / fig_h
    fig = plt.figure(figsize=(10.6, fig_h))
    outer = gridspec.GridSpec(
        n_rows, 5, figure=fig,
        top=top_frac, bottom=bot_frac, left=0.075, right=0.935,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.055],
        wspace=0.07, hspace=0.28,
    )

    col_headers = [
        "Input",
        "Ground Truth",
        "PCA-FP16 (full)",
        "Comp-LDCT-GPTQ4 ★ (64 KiB)",
    ]
    row_meta_out: list[dict[str, Any]] = []
    cmap_obj = plt.get_cmap(cmap_name)

    for r_idx, rec in enumerate(records):
        vmin, vmax = shared_color_limits(rec["map_fp16"])
        norm = colors.Normalize(vmin=vmin, vmax=vmax)
        gt_vis = make_gt_overlay(rec["rgb_256"], rec["gt_mask"])

        panels = [
            ("input", rec["rgb_256"], None, f"{rec['defect_type']}"),
            ("gt", gt_vis, None, f"defect {100.0 * float(rec['gt_mask'].mean()):.1f}% area"),
            (
                "fp16",
                rec["rgb_256"],
                rec["map_fp16"],
                f"{rec['kib_fp16']:,.0f} KiB · PRO {rec['img_aupro5_fp16']:.1f} · AP {rec['img_pixel_ap_fp16']:.1f}",
            ),
            (
                "gptq4",
                rec["rgb_256"],
                rec["map_gptq4"],
                f"{rec['kib_gptq4']:.1f} KiB · PRO {rec['img_aupro5_gptq4']:.1f} · AP {rec['img_pixel_ap_gptq4']:.1f}",
            ),
        ]

        for c_idx, (_kind, base_img, hmap, cap) in enumerate(panels):
            ax = fig.add_subplot(outer[r_idx, c_idx])
            ax.imshow(base_img)
            if hmap is not None:
                ax.imshow(hmap, cmap=cmap_obj, norm=norm, alpha=alpha, interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(BORDER)
                sp.set_linewidth(0.8)

            if r_idx == 0:
                ax.set_title(col_headers[c_idx], fontsize=10.0, fontweight="bold", pad=8, color=INK)
            if c_idx == 0:
                ds_lbl = DATASET_DISPLAY.get(rec["dataset"], rec["dataset"])
                ax.set_ylabel(
                    f"{ds_lbl}\n{rec['category']}",
                    fontsize=9.5, fontweight="bold", color=INK, labelpad=8,
                )
            ax.set_xlabel(cap, fontsize=8.0, color=INK2, labelpad=4)

        cax = fig.add_subplot(outer[r_idx, 4])
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.ax.tick_params(labelsize=7.5, colors=INK2, length=2)
        cbar.set_ticks([vmin, 0.5 * (vmin + vmax), vmax])
        cbar.set_ticklabels([f"{vmin:.1f}×", f"{0.5 * (vmin + vmax):.1f}×", f"{vmax:.1f}×"])
        cbar.outline.set_edgecolor(BORDER)
        cbar.outline.set_linewidth(0.6)

        row_meta_out.append({
            "dataset": rec["dataset"],
            "category": rec["category"],
            "selection_mode": rec["selection_mode"],
            "rel_path": rec["rel_path"],
            "defect_type": rec["defect_type"],
            "kib_fp16": round(rec["kib_fp16"], 2),
            "kib_gptq4": round(rec["kib_gptq4"], 2),
            "norm_baseline_fp16": round(rec.get("norm_baseline_fp16", 1.0), 4),
            "norm_baseline_gptq4": round(rec.get("norm_baseline_gptq4", 1.0), 4),
            "img_aupro5_fp16": round(rec["img_aupro5_fp16"], 2),
            "img_aupro5_gptq4": round(rec["img_aupro5_gptq4"], 2),
            "img_pixel_ap_fp16": round(rec["img_pixel_ap_fp16"], 2),
            "img_pixel_ap_gptq4": round(rec["img_pixel_ap_gptq4"], 2),
            "shared_vmin": round(vmin, 4),
            "shared_vmax": round(vmax, 4),
        })

    suptitle_y = 1.0 - 0.14 / fig_h
    subtitle_y = 1.0 - 0.36 / fig_h
    fig.text(0.075, suptitle_y, title, ha="left", va="top", fontsize=12.0, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.075, subtitle_y, subtitle, ha="left", va="top", fontsize=8.8, color=INK2)

    if save_svg:
        _save_figure(fig, out_base)
    else:
        out_base.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)
    return row_meta_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render qualitative heatmap figures from .npz bundles.")
    ap.add_argument("--bundles", nargs="*", default=None, help="Explicit .npz bundle paths")
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "assets" / "heatmaps"))
    ap.add_argument("--cmap", type=str, default="turbo")
    ap.add_argument("--alpha", type=float, default=0.50)
    ap.add_argument("--svg", action="store_true", help="Also emit .svg alongside .png for combined figures")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    bundle_paths = (
        [Path(p) for p in args.bundles]
        if args.bundles
        else default_bundles(out_dir)
    )
    if not bundle_paths:
        raise FileNotFoundError(f"No .npz bundles found under {out_dir / 'bundles'}")

    records = load_bundles(bundle_paths)
    if not records:
        raise ValueError("Loaded 0 heatmap records from supplied bundles")

    main_recs = [r for r in records if r["selection_mode"] != "worst"]
    fail_recs = [r for r in records if r["selection_mode"] == "worst"]

    subtitle = (
        "100%-train full-frame (256x256, DINOv2-B/14). Maps scaled by train E[score]=tr(Q^T Sigma Q); shared PCA-FP16 row scale."
    )

    meta: dict[str, Any] = {"bundles": [p.name for p in bundle_paths], "main": [], "failures": [], "panels": []}
    if main_recs:
        meta["main"] = render_grid(
            main_recs,
            out_dir / "fig_qualitative_main",
            title="Qualitative anomaly localization: 64 KiB Comp-LDCT-GPTQ4 matches uncompressed PCA-FP16",
            subtitle=subtitle,
            cmap_name=args.cmap,
            alpha=args.alpha,
            save_svg=args.svg,
        )
    if fail_recs:
        meta["failures"] = render_grid(
            fail_recs,
            out_dir / "fig_qualitative_failures",
            title="Challenging / low-scoring failure cases (objective transparency)",
            subtitle=subtitle,
            cmap_name=args.cmap,
            alpha=args.alpha,
            save_svg=args.svg,
        )

    panels_dir = out_dir / "panels"
    for rec in records:
        panel_name = f"{rec['dataset']}_{rec['category']}"
        if rec["selection_mode"] == "worst":
            panel_name += "_failure"
        ds_lbl = DATASET_DISPLAY.get(rec["dataset"], rec["dataset"])
        p_meta = render_grid(
            [rec],
            panels_dir / panel_name,
            title=f"{ds_lbl} — {rec['category']} ({rec['defect_type']})",
            subtitle=f"Shared PCA-FP16 color scale; per-image AUPRO@5 and Pixel AP shown below maps",
            cmap_name=args.cmap,
            alpha=args.alpha,
            save_svg=False,
        )
        meta["panels"].extend(p_meta)

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[render_heatmaps] rendered {len(main_recs)} main + {len(fail_recs)} failure rows into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
