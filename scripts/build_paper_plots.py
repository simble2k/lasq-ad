"""Publication-grade Springer LNCS Quantitative Figure Builder (300 DPI PDF + PNG).

Builds the five quantitative paper figures directly from ``results/tables/*.csv`` and ``data/sota_lowmem/``:
  1. ``fig_paper_tradeoff.{pdf,png}``         -- Sec. 4.4 (Real-IAD accuracy vs. per-class memory & Total(n) scaling)
  2. ``fig_paper_budget.{pdf,png}``           -- Sec. 4.5 (100%-train Dev-27 budget curve vs. FP32 oracle & controls)
  3. ``fig_paper_subspacead_g.{pdf,png}``     -- Sec. 4.6 (Compressing SubspaceAD-G ViT-g on Real-IAD & Dev-27)
  4. ``fig_paper_realiad_per_class.{pdf,png}``-- Sec. 4.4 / Appendix (30-class Real-IAD per-class comparison across 5 models)
  5. ``fig_paper_latency_vram.{pdf,png}``     -- Sec. 4.4 (Controlled Tesla T4 scoring/switch latency & peak VRAM)

Outputs are written to ``assets/paper_figures/`` (separate from ``results/`` so
``scripts/build_results.py --check`` remains untouched).

Usage:
    python scripts/build_paper_plots.py
    python scripts/build_paper_plots.py --out-dir assets/paper_figures
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "results" / "tables"
DEFAULT_OUT_DIR = REPO_ROOT / "assets" / "paper_figures"

# Color-blind-safe academic palette consistent with scripts/figures.py
C_BLUE = "#1f66c1"    # LASQ-AD / Comp-LDCT-GPTQ4
C_GREEN = "#1b8a5a"   # Comp-INT8 (control)
C_ORANGE = "#d96b1f"  # PCA-LDCT-GPTQ4 / PatchCore
C_PURPLE = "#6b46c1"  # SubspaceAD-G
C_TEAL = "#0f8b8d"    # Comp-LDCT-RTN4
C_RED = "#c0392b"     # STFPM / highlights
C_GRAY = "#555555"    # Oracle / reference
C_LIGHT = "#999999"   # Secondary baselines
INK = "#1a1a1a"
GRID = "#e5e5e5"


def _configure_lncs_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.4,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.solid_capstyle": "round",
    })


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[plot] Saved {pdf_p} ({pdf_p.stat().st_size / 1024:.1f} KiB) & {png_p}")


def build_tradeoff_figure(tables_dir: Path, out_dir: Path) -> None:
    """Sec. 4.4: Left = Real-IAD AUPRO@5 vs. per-class KiB; Right = Total(n) vs. #classes."""
    _configure_lncs_style()
    rows = [r for r in _read_csv(tables_dir / "sota_lowmem_comparison.csv") if r["dataset"] == "realiad"]
    by_m = {r["method"]: r for r in rows}

    # Springer LNCS \textwidth = 12.2 cm = 4.803 in
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(4.803, 2.50), dpi=300)
    fig.subplots_adjust(wspace=0.40)

    # --- Panel (a): AUPRO@5 vs per-class memory (Real-IAD, 30 classes) ---
    # Label offsets (dx_pts, dy_pts, ha, va) tuned cleanly to avoid any overlap
    specs: list[tuple[str, str, str, str, float, tuple[float, float, str, str]]] = [
        ("Comp-LDCT-GPTQ4", "LASQ-AD\n(64 KiB)", C_BLUE, "*", 70, (-2, -11, "left", "top")),
        ("Comp-INT8", "Comp-INT8", C_GREEN, "D", 22, (0, 5, "center", "bottom")),
        ("SubspaceAD-G", "SubspaceAD-G", C_PURPLE, "^", 28, (5, 2, "left", "bottom")),
        ("LocalSubspaceAD-B (re-implemented)", "LocalSubAD-B", C_LIGHT, "s", 20, (-5, 0, "right", "center")),
        ("AnomalyDINO-S", "AnomalyDINO-S", C_LIGHT, "o", 20, (-5, 0, "right", "center")),
        ("PatchCore WRN50 1%", "PC WRN50 1%", C_ORANGE, "o", 20, (-5, -2, "right", "center")),
        ("STFPM-MobileNetV2", "STFPM-MNV2", C_RED, "v", 22, (5, 0, "left", "center")),
        ("PatchCore-Edge", "PatchCore-Edge", C_ORANGE, "s", 20, (5, -1, "left", "center")),
        ("PaDiM-Edge", "PaDiM-Edge", C_LIGHT, "d", 18, (5, -1, "left", "center")),
        ("PatchCore-Lite (paper formula)", "PatchCore-Lite", C_LIGHT, "o", 18, (5, -1, "left", "center")),
        ("PaDiM-Lite", "PaDiM-Lite", C_LIGHT, "o", 18, (5, 0, "left", "center")),
    ]

    for key, label, col, mk, sz, (dx, dy, ha, va) in specs:
        if key not in by_m:
            continue
        x = float(by_m[key]["class_kib"])
        y = float(by_m[key]["aupro_05"])
        is_ours = key == "Comp-LDCT-GPTQ4"
        axL.scatter([x], [y], s=sz, marker=mk, color=col, edgecolors="white", linewidths=0.6, zorder=5 if is_ours else 3)
        axL.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.6 if not is_ours else 6.1,
            fontweight="bold" if is_ours else "normal",
            color=col if is_ours else "#333333",
            ha=ha,
            va=va,
            linespacing=1.05,
        )

    axL.set_xscale("log")
    axL.set_xlim(35, 5e6)
    axL.set_ylim(14, 98)
    axL.set_xticks([64, 1024, 16384, 262144, 2097152])
    axL.set_xticklabels(["64K", "1M", "16M", "256M", "2G"])
    axL.xaxis.set_minor_locator(NullLocator())
    axL.set_xlabel("Per-class memory (bytes, log)")
    axL.set_ylabel("Real-IAD AUPRO@5% (%)")
    axL.set_title("(a) Accuracy vs. per-class memory")

    # --- Panel (b): Total(n) = Shared + n * PerClass vs. number of classes n ---
    ns = np.geomspace(1, 5000, 200)
    curves: list[tuple[str, str, str, str, float]] = [
        ("Comp-LDCT-GPTQ4", "LASQ-AD (64 KiB)", C_BLUE, "-", 1.7),
        ("Comp-INT8", "Comp-INT8 (256 KiB)", C_GREEN, "--", 1.15),
        ("STFPM-MobileNetV2", "STFPM-MNV2", C_RED, "-.", 1.15),
        ("PatchCore-Lite (paper formula)", "PatchCore-Lite", C_LIGHT, ":", 1.15),
        ("PatchCore-Edge", "PatchCore-Edge", C_ORANGE, "-.", 1.1),
        ("SubspaceAD-G", "SubspaceAD-G", C_PURPLE, "--", 1.15),
    ]
    for key, label, col, ls, lw in curves:
        if key not in by_m:
            continue
        shared = float(by_m[key]["shared_mib"])
        per_cls_mib = float(by_m[key]["class_kib"]) / 1024.0
        tot = shared + ns * per_cls_mib
        axR.plot(ns, tot, label=label, color=col, linestyle=ls, linewidth=lw, zorder=4 if key == "Comp-LDCT-GPTQ4" else 3)

    # Mark crossover between LASQ-AD and STFPM-MobileNetV2 (~140 classes)
    if "Comp-LDCT-GPTQ4" in by_m and "STFPM-MobileNetV2" in by_m:
        s1, c1 = float(by_m["Comp-LDCT-GPTQ4"]["shared_mib"]), float(by_m["Comp-LDCT-GPTQ4"]["class_kib"]) / 1024.0
        s2, c2 = float(by_m["STFPM-MobileNetV2"]["shared_mib"]), float(by_m["STFPM-MobileNetV2"]["class_kib"]) / 1024.0
        if c2 > c1:
            n_cross = (s1 - s2) / (c2 - c1)
            y_cross = s1 + n_cross * c1
            axR.scatter([n_cross], [y_cross], s=22, color=INK, zorder=6)
            axR.annotate(
                f"~{int(round(n_cross))} cls",
                xy=(n_cross, y_cross),
                xytext=(4, -10),
                textcoords="offset points",
                fontsize=5.5,
                color=INK,
            )

    axR.set_xscale("log")
    axR.set_yscale("log")
    axR.set_xlim(1, 5000)
    axR.set_ylim(1, 6e5)  # headroom so the legend sits above every curve
    axR.set_xticks([1, 10, 100, 1000, 5000])
    axR.set_xticklabels(["1", "10", "100", "1k", "5k"])
    axR.set_yticks([1, 10, 100, 1024, 10240, 102400])
    axR.set_yticklabels(["1 MiB", "10 MiB", "100 MiB", "1 GiB", "10 GiB", "100 GiB"])
    axR.xaxis.set_minor_locator(NullLocator())
    axR.yaxis.set_minor_locator(NullLocator())
    axR.set_xlabel("Number of product classes $n$ (log)")
    axR.set_ylabel("Total memory (log)")
    axR.set_title("(b) Total memory scaling")
    axR.legend(loc="upper left", fontsize=5.5, handlelength=1.8, borderaxespad=0.2, labelspacing=0.25)

    _save(fig, out_dir, "fig_paper_tradeoff")


def build_budget_figure(tables_dir: Path, out_dir: Path) -> None:
    """Sec. 4.5: 100%-train Dev-27 budget curve (LASQ-AD vs. FP32 Oracle & controls)."""
    _configure_lncs_style()
    rows = _read_csv(tables_dir / "benchmark_100pct_results.csv")
    base = [r for r in rows if r["scales"] == "392+784" and r["blocks"] == "5-8" and r["variant"] == ""]

    def _pts(method: str, budgets: list[str]) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        idx = {(r["method"], r["budget"]): r for r in base}
        for b in budgets:
            if (method, b) in idx:
                r = idx[(method, b)]
                xs.append(float(r["kib"]))
                ys.append(float(r["aupro5"]))
        return xs, ys

    # For Oracle FP32 (same columns as LASQ-AD at 16k/32k/64k/128k/full), plot at the same budget x-positions!
    idx_base = {(r["method"], r["budget"]): r for r in base}
    lasq_budgets = ["16k", "32k", "64k", "128k", "full"]
    x_lasq, y_lasq = _pts("Comp-LDCT-GPTQ4", lasq_budgets)
    lasq_by_budget = {
        b: (float(idx_base[("Comp-LDCT-GPTQ4", b)]["kib"]), float(idx_base[("Comp-LDCT-GPTQ4", b)]["aupro5"]))
        for b in lasq_budgets
        if ("Comp-LDCT-GPTQ4", b) in idx_base
    }

    x_ora, y_ora = [], []
    ora_by_budget: dict[str, float] = {}
    for b in lasq_budgets:
        if b not in lasq_by_budget:
            continue
        m_key = "Comp-FP16" if b == "full" else "Comp-FP32"
        if (m_key, b) in idx_base:
            x_ora.append(lasq_by_budget[b][0])
            y_val = float(idx_base[(m_key, b)]["aupro5"])
            y_ora.append(y_val)
            ora_by_budget[b] = y_val

    x_int8, y_int8 = _pts("Comp-INT8", ["16k", "32k", "64k", "128k", "256k"])
    x_pca4, y_pca4 = _pts("PCA-LDCT-GPTQ4", ["16k", "32k", "64k", "128k", "256k"])
    ref_fp16 = float(idx_base[("PCA-FP16", "full")]["aupro5"])
    ref_kib = float(idx_base[("PCA-FP16", "full")]["kib"])

    fig, ax = plt.subplots(figsize=(4.803, 2.35), dpi=300)

    ax.axhline(ref_fp16, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
    ax.text(14.5, ref_fp16 + 0.35, f"PCA-FP16 uncompressed ({ref_kib:,.1f} KiB): {ref_fp16:.1f}%", fontsize=6.0, color="#444444")

    ax.plot(x_ora, y_ora, color=C_GRAY, linestyle=":", marker="x", markersize=4.5, linewidth=1.2, label="FP32 oracle (same columns)", zorder=3)
    ax.plot(x_lasq, y_lasq, color=C_BLUE, linestyle="-", marker="o", markersize=4.2, linewidth=1.65, label="LASQ-AD (Comp-LDCT-GPTQ4)", zorder=5)
    ax.plot(x_int8, y_int8, color=C_GREEN, linestyle="-.", marker="s", markersize=3.6, linewidth=1.2, label="Comp-INT8 (control)", zorder=4)
    ax.plot(x_pca4, y_pca4, color=C_ORANGE, linestyle="--", marker="^", markersize=3.8, linewidth=1.2, label="PCA-LDCT-GPTQ4 (principal side)", zorder=3)

    # Annotate key 64 KiB operating point in clean open space below curves
    if "64k" in lasq_by_budget and "64k" in ora_by_budget:
        x64, y64 = lasq_by_budget["64k"]
        ax.annotate(
            f"64 KiB: {y64:.1f}%\n(oracle {ora_by_budget['64k']:.1f}%)",
            xy=(x64, y64),
            xytext=(16, -42),
            textcoords="offset points",
            fontsize=6.0,
            fontweight="bold",
            color=C_BLUE,
            arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.75},
        )

    ax.set_xscale("log", base=2)
    ticks = [16, 32, 64, 128, 256]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t}" for t in ticks])
    ax.set_xlim(13.5, 310)
    ax.set_ylim(66.5, 87.2)
    ax.set_xlabel("Per-class memory budget (KiB, log$_2$ scale)")
    ax.set_ylabel("Dev-27 AUPRO@5% (%)")
    ax.set_title("100%-train Dev-27 rate–quality curve vs. unquantized column oracle")
    ax.legend(loc="lower right", fontsize=6.0, handlelength=2.0)

    _save(fig, out_dir, "fig_paper_budget")


def build_subspacead_g_figure(tables_dir: Path, out_dir: Path) -> None:
    """Sec. 4.6 (Q5): Compressing SubspaceAD-G (ViT-g/14, 672px) on Real-IAD and Dev-27."""
    _configure_lncs_style()
    rows = _read_csv(tables_dir / "subspacead_g_compression.csv")
    sota = _read_csv(tables_dir / "sota_lowmem_comparison.csv")
    sota_idx = {(r["dataset"], r["method"]): float(r["aupro_05"]) for r in sota}
    lasq_b_realiad = sota_idx.get(("realiad", "Comp-LDCT-GPTQ4"), 89.16)
    lasq_b_dev27 = 0.5 * (
        sota_idx.get(("mvtec_ad", "Comp-LDCT-GPTQ4"), 83.36)
        + sota_idx.get(("visa", "Comp-LDCT-GPTQ4"), 85.43)
    )

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(4.803, 2.35), dpi=300)
    fig.subplots_adjust(wspace=0.26)

    panels = [
        (axL, "realiad", "(a) Real-IAD (30 classes)", lasq_b_realiad, (88.2, 92.1)),
        (axR, "dev27", "(b) Dev-27 (MVTec + VisA)", lasq_b_dev27, (80.8, 86.3)),
    ]

    for ax, bm, title, lasq_b_ref, ylim in panels:
        sub = {r["arm"]: r for r in rows if r["benchmark"] == bm}
        fp32_val = float(sub["SubspaceAD-G-FP32"]["aupro5"])
        fp32_kib = float(sub["SubspaceAD-G-FP32"]["raw_kib"])

        # Main LASQ-AD codec curve on SubspaceAD-G
        gptq_arms = ["Comp-LDCT-GPTQ4_64k", "Comp-LDCT-GPTQ4_128k", "Comp-LDCT-GPTQ4_256k", "Comp-LDCT-GPTQ4_full"]
        xs = [float(sub[a]["raw_kib"]) for a in gptq_arms if a in sub]
        ys = [float(sub[a]["aupro5"]) for a in gptq_arms if a in sub]

        ax.axhline(fp32_val, color=C_PURPLE, linestyle="--", linewidth=0.9, zorder=1)
        ax.text(56, fp32_val + 0.12, f"SubG FP32 ({fp32_kib/1024:.1f} MiB): {fp32_val:.1f}%", fontsize=5.5, color=C_PURPLE)

        ax.axhline(lasq_b_ref, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
        ax.text(56, lasq_b_ref + 0.08 if bm == "realiad" else lasq_b_ref - 0.36,
                f"LASQ-AD DINOv2-B (64 KiB): {lasq_b_ref:.1f}%", fontsize=5.3, color="#555555")

        ax.plot(xs, ys, color=C_BLUE, marker="o", markersize=4.0, linewidth=1.6, label="SubG + LASQ-AD (4-bit)", zorder=5)

        # Plot Comp-INT8 @ 256k and PCA-LDCT-GPTQ4 @ 256k (plus curves on Dev-27)
        if bm == "dev27":
            rtn_arms = ["Comp-LDCT-RTN4_64k", "Comp-LDCT-RTN4_128k", "Comp-LDCT-RTN4_256k", "Comp-LDCT-RTN4_full"]
            ax.plot(
                [float(sub[a]["raw_kib"]) for a in rtn_arms if a in sub],
                [float(sub[a]["aupro5"]) for a in rtn_arms if a in sub],
                color=C_TEAL, linestyle="-.", marker="v", markersize=3.2, linewidth=1.05, label="Comp-LDCT-RTN4", zorder=3,
            )
            pca_arms = ["PCA-LDCT-GPTQ4_64k", "PCA-LDCT-GPTQ4_128k", "PCA-LDCT-GPTQ4_256k"]
            ax.plot(
                [float(sub[a]["raw_kib"]) for a in pca_arms if a in sub],
                [float(sub[a]["aupro5"]) for a in pca_arms if a in sub],
                color=C_ORANGE, linestyle="--", marker="^", markersize=3.2, linewidth=1.05, label="PCA-LDCT-GPTQ4", zorder=3,
            )
        else:
            if "Comp-INT8_256k" in sub:
                ax.scatter([float(sub["Comp-INT8_256k"]["raw_kib"])], [float(sub["Comp-INT8_256k"]["aupro5"])],
                           color=C_GREEN, marker="s", s=24, label="Comp-INT8 (256 KiB)", zorder=4)
            if "PCA-LDCT-GPTQ4_256k" in sub:
                ax.scatter([float(sub["PCA-LDCT-GPTQ4_256k"]["raw_kib"])], [float(sub["PCA-LDCT-GPTQ4_256k"]["aupro5"])],
                           color=C_ORANGE, marker="^", s=26, label="PCA-LDCT-GPTQ4 (256 KiB)", zorder=4)

        # Highlight 256 KiB (23x compression)
        if "Comp-LDCT-GPTQ4_256k" in sub:
            x256 = float(sub["Comp-LDCT-GPTQ4_256k"]["raw_kib"])
            y256 = float(sub["Comp-LDCT-GPTQ4_256k"]["aupro5"])
            ax.annotate(
                f"256 KiB (23×)\n{y256:.1f}%",
                xy=(x256, y256),
                xytext=(-62, -46) if bm == "realiad" else (-68, -28),
                textcoords="offset points",
                fontsize=5.4,
                fontweight="bold",
                color=C_BLUE,
                arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.65},
            )

        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator([64, 128, 256, 512]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(["64", "128", "256", "512"])
        ax.set_xlim(52, 560)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Per-class memory (KiB, log$_2$)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=5.3, handlelength=1.6, borderaxespad=0.2)

    axL.set_ylabel("AUPRO@5% (%)")
    _save(fig, out_dir, "fig_paper_subspacead_g")


def build_realiad_per_class_figure(data_dir: Path, out_dir: Path) -> None:
    """Sec. 4.4 / Appendix: 30-class Real-IAD AUPRO@5% dot plot across 5 representative models."""
    _configure_lncs_style()
    rows = [
        r for r in _read_csv(data_dir / "sota_lowmem" / "sota_lowmem_per_class.csv")
        if r["dataset"] == "realiad" and r.get("seed", "0") == "0"
    ]

    methods: list[tuple[str, str, str, str, float]] = [
        ("ours_s2_64k", "LASQ-AD (64 KiB)", C_BLUE, "o", 26),
        ("subspacead_g", "SubspaceAD-G (5.9 MiB)", C_PURPLE, "^", 22),
        ("anomalydino_s", "AnomalyDINO-S (1.8 GiB)", C_TEAL, "D", 17),
        ("patchcore_wrn50_1pct", "PatchCore WRN50 1%", C_ORANGE, "s", 16),
        ("stfpm_mbv2_official", "STFPM-MobileNetV2", C_RED, "v", 17),
    ]

    by_cat: dict[str, dict[str, float]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], {})[r["method_id"]] = float(r["aupro_05_pct"])

    cats = sorted(by_cat.keys(), key=lambda c: by_cat[c].get("ours_s2_64k", 0.0))
    ys = np.arange(len(cats))

    fig, ax = plt.subplots(figsize=(4.803, 5.25), dpi=300)

    # Subtle range line per class connecting lowest to highest among the 5 methods
    for i, cat in enumerate(cats):
        vals = [by_cat[cat][m] for m, *_ in methods if m in by_cat[cat]]
        if vals:
            ax.plot([min(vals), max(vals)], [i, i], color="#d9d9d9", linewidth=1.0, zorder=1)

    for m_id, label, col, mk, sz in reversed(methods):
        xs = [by_cat[c].get(m_id, np.nan) for c in cats]
        z = 5 if m_id == "ours_s2_64k" else 3
        ax.scatter(xs, ys, s=sz, marker=mk, color=col, edgecolors="white", linewidths=0.45, label=label, zorder=z)

    lasq_mean = float(np.mean([by_cat[c]["ours_s2_64k"] for c in cats if "ours_s2_64k" in by_cat[c]]))
    ax.axvline(lasq_mean, color=C_BLUE, linestyle="--", linewidth=0.8, alpha=0.8, zorder=2)
    ax.text(lasq_mean - 0.8, 0.0, f"LASQ-AD mean: {lasq_mean:.1f}%", fontsize=5.8, color=C_BLUE, ha="right", va="center", fontweight="bold")

    ax.set_yticks(ys)
    ax.set_yticklabels([c.replace("_", " ") for c in cats], fontsize=6.0)
    ax.set_xlim(28, 100)
    ax.set_ylim(-0.8, len(cats) - 0.2)
    ax.set_xlabel("Real-IAD AUPRO@5% (%)")
    ax.set_title("Per-class localization across all 30 Real-IAD categories")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", fontsize=5.6, ncol=1, framealpha=0.95, frameon=True, edgecolor="#dddddd")

    _save(fig, out_dir, "fig_paper_realiad_per_class")


def build_latency_vram_figure(tables_dir: Path, out_dir: Path) -> None:
    """Sec. 4.4: Controlled single-GPU (Tesla T4, batch=1) scoring/switch latency & peak VRAM."""
    _configure_lncs_style()
    rows = _read_csv(tables_dir / "latency_vram_same_gpu.csv")
    by_m = {r["method"]: r for r in rows}

    order: list[tuple[str, str, str]] = [
        ("Comp-LDCT-GPTQ4 @ 64 KiB (DINOv2-B, 392+784)", "LASQ-AD (DINOv2-B, 64 KiB)", C_BLUE),
        ("Comp-INT8 @ 256 KiB (DINOv2-B, 392+784)", "Comp-INT8 (DINOv2-B, 256 KiB)", C_GREEN),
        ("PCA-FP16 full (DINOv2-B, 392+784)", "PCA-FP16 (DINOv2-B, uncomp.)", C_GRAY),
        ("Comp-LDCT-GPTQ4 @ 64 KiB (DINOv2-S, 392+784)", "LASQ-AD (DINOv2-S, 37 KiB)", C_TEAL),
        ("SubspaceAD-G + Comp-LDCT-GPTQ4 @ 256 KiB", "SubG + LASQ-AD (256 KiB)", C_BLUE),
        ("SubspaceAD-G FP32 (DINOv2-G, 672)", "SubspaceAD-G (FP32, 5.3 MiB)", C_PURPLE),
        ("PatchCore WRN50 1% (224)", "PatchCore WRN50 1%", C_ORANGE),
        ("STFPM-MobileNetV2 (256)", "STFPM-MobileNetV2", C_RED),
    ]
    picked = [(lbl, by_m[k], col) for k, lbl, col in order if k in by_m]
    picked.reverse()  # top-to-bottom order

    ys = np.arange(len(picked))
    labels = [p[0] for p in picked]
    scoring = [float(p[1]["scoring_p50_ms"]) for p in picked]
    switch = [float(p[1]["switch_p50_ms"]) for p in picked]
    vram = [float(p[1]["peak_vram_mib"]) for p in picked]
    colors_bar = [p[2] for p in picked]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(4.803, 2.55), dpi=300, sharey=True)
    fig.subplots_adjust(wspace=0.14)

    h = 0.36
    axL.barh(ys + h / 2, scoring, height=h, color=C_BLUE, alpha=0.90, label="Scoring p50 (ms)")
    axL.barh(ys - h / 2, switch, height=h, color="#9ab8de", alpha=0.95, label="Class-switch p50 (ms)")
    for y, s, sw in zip(ys, scoring, switch):
        axL.text(s + 0.15, y + h / 2, f"{s:.2f}", va="center", fontsize=5.3, color=INK)
        axL.text(sw + 0.15, y - h / 2, f"{sw:.2f}", va="center", fontsize=5.3, color="#555555")
    axL.set_yticks(ys)
    axL.set_yticklabels(labels, fontsize=5.8)
    axL.set_xlim(0, 10.6)
    axL.set_xlabel("Latency on Tesla T4 (ms, batch=1)")
    axL.set_title("(a) Scoring & class-switch time")
    axL.grid(axis="y", visible=False)
    axL.legend(loc="center right", bbox_to_anchor=(1.0, 0.56), fontsize=5.2, framealpha=0.95, frameon=True, edgecolor="#dddddd")

    axR.barh(ys, vram, height=0.58, color=colors_bar, alpha=0.88)
    for y, v in zip(ys, vram):
        axR.text(v + 30, y, f"{v:.0f}", va="center", fontsize=5.4, color=INK)
    axR.set_xlim(0, 2150)
    axR.set_xlabel("Peak GPU VRAM (MiB)")
    axR.set_title("(b) Peak GPU memory")
    axR.grid(axis="y", visible=False)

    _save(fig, out_dir, "fig_paper_latency_vram")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Springer LNCS quantitative paper plots from results/tables/*.csv.")
    ap.add_argument("--tables-dir", type=str, default=str(TABLES_DIR))
    ap.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"))
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args(argv)

    tdir = Path(args.tables_dir)
    ddir = Path(args.data_dir)
    odir = Path(args.out_dir)
    build_tradeoff_figure(tdir, odir)
    build_budget_figure(tdir, odir)
    build_subspacead_g_figure(tdir, odir)
    build_realiad_per_class_figure(ddir, odir)
    build_latency_vram_figure(tdir, odir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
