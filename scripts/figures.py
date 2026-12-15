"""Presentation figures (PNG for slides + SVG for the web), built from the same data as the tables.

Called by scripts/build_results.py. Design rules: one colour per method across every
figure (validated colour-blind-safe categorical palette, fixed slot order), thin
marks, recessive grid, no truncated bar axes (dot plots instead), the uncompressed
reference drawn as a dashed line carrying its name and value. Every number shown
here is also in results/tables/.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # Segoe UI falls back to DejaVu Sans off Windows
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

# Reference palette (dataviz skill), light mode; slots in fixed order.
SLOT = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600", 5: "#ee7fac", 6: "#008a17", 7: "#6a4ce2", 8: "#ec4647"}
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
OURS_DOT, OTHER_DOT = "#257de0", "#84b9f3"
METHOD_COLOR = {  # colour follows the method, never its rank
    "Comp-LDCT-GPTQ4": SLOT[1], "Comp-INT8": SLOT[2], "Comp-LDCT-RTN4": SLOT[3], "PCA-INT8": SLOT[4],
    "RP-PCA-Tight-FP16": SLOT[5],
}
MARKER = {"Comp-LDCT-GPTQ4": "o", "Comp-INT8": "s", "Comp-LDCT-RTN4": "D", "PCA-INT8": "v", "RP-PCA-Tight-FP16": "^"}
OURS = {"Comp-LDCT-GPTQ4", "Comp-INT8"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 10.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.labelcolor": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "svg.hashsalt": "sc203", "svg.fonttype": "none", "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def _label(m: str) -> str:
    return f"{m} ★" if m in OURS else m


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def rate_quality(out: Path, dev: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for m in METHOD_COLOR:
        pts = sorted((r["kib"], r["aupro5"]) for r in dev if r["method"] == m and r["scales"] == "392+784"
                     and r["budget"] in ("16k", "32k", "64k", "128k", "256k", "full"))
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=METHOD_COLOR[m], linewidth=2, zorder=3)
        ax.scatter(xs, ys, s=46, marker=MARKER[m], color=METHOD_COLOR[m], edgecolors=SURFACE, linewidths=2,
                   zorder=4, label=_label(m))
    ref = next(r for r in dev if r["method"] == "PCA-FP16" and r["budget"] == "full" and r["scales"] == "392+784")
    ax.axhline(ref["aupro5"], color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
    ax.text(15, ref["aupro5"] + 0.25, f"PCA-FP16, full rank ({ref['kib']:,.0f} KiB): {ref['aupro5']:.2f}",
            color=INK2, fontsize=9.5, va="bottom")
    ax.set_xscale("log", base=2)
    ticks = [16, 32, 64, 128, 256, 512, 1024]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_xlim(13, 1100)
    ax.set_ylim(66, 86)
    ax.set_xlabel("Bank size per product class (KiB, log scale)")
    ax.set_ylabel("AUPRO@5 on Dev-27 (%)")
    ax.set_title("Accuracy vs. memory: the complement codecs stay near the uncompressed reference")
    ax.legend(loc="lower right", fontsize=9.5, handlelength=1.6)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "fig1_rate_quality")


def dot_plot_64k(out: Path, dev: list[dict]) -> None:
    order = ["Comp-LDCT-GPTQ4", "Comp-INT8", "Comp-LDCT-RTN4", "RP-PCA-Tight-FP16", "PCA-LDCT-Clip4",
             "PCA-LDCT-GPTQ4", "RP-PCA-FP16", "PCA-FP16", "Coreset-PQ16-1NN", "Coreset-INT8-1NN"]
    idx = {r["method"]: r for r in dev if r["budget"] == "64k" and r["scales"] == "392+784"}
    rows = [idx[m] for m in order if m in idx]
    rows.sort(key=lambda r: r["aupro5"])
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ys = range(len(rows))
    for y, r in zip(ys, rows):
        c = OURS_DOT if r["method"] in OURS else OTHER_DOT
        ax.plot([55, r["aupro5"]], [y, y], color=GRID, linewidth=1, zorder=1)
        ax.scatter([r["aupro5"]], [y], s=80, color=c, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.text(r["aupro5"] + 0.5, y, f"{r['aupro5']:.2f}", va="center", color=INK, fontsize=9.5)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([_label(r["method"]) if r["method"] != "PCA-FP16" else "PCA-FP16 (truncated)" for r in rows],
                       color=INK)
    ax.set_xlim(55, 88)
    ax.set_xlabel("AUPRO@5 on Dev-27 (%), every bank capped at 64 KiB per class")
    ax.set_title("At 64 KiB the proposed INT4 codec leads every same-feature baseline")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    _save(fig, out, "fig2_dev27_64k")


def external(tables: Path, out: Path) -> None:
    rows = _read(tables / "external_all.csv")
    sets = [("mpdd", "all", "MPDD"), ("mvtec_loco", "structural", "MVTec LOCO (structural)"),
            ("mvtec_ad2", "test_public", "MVTec AD 2 (public)"), ("kolektorsdd2", "all", "KolektorSDD2")]
    methods = ["Comp-LDCT-GPTQ4", "Comp-INT8", "RP-PCA-Tight-FP16", "PCA-LDCT-Clip4", "Coreset-PQ16-1NN"]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6), sharey=True)
    for ax, (ds, sub, title) in zip(axes, sets):
        idx = {(r["method"], r["budget"]): r for r in rows if r["dataset"] == ds and r["subset"] == sub
               and r["scales"] == "392+784"}
        vals = [(y, m, float(idx[(m, "64k")]["aupro5"])) for y, m in enumerate(methods) if (m, "64k") in idx]
        ref = float(idx[("PCA-FP16", "full")]["aupro5"])
        lo = min(v for _, _, v in vals + [(0, "", ref)])
        hi = max(v for _, _, v in vals + [(0, "", ref)])
        box = {"boxstyle": "round,pad=0.15", "facecolor": SURFACE, "edgecolor": "none"}
        for y, m, v in vals:
            c = OURS_DOT if m in OURS else OTHER_DOT
            ax.scatter([v], [y], s=70, color=c, edgecolors=SURFACE, linewidths=2, zorder=4)
            ax.text(v, y - 0.22, f"{v:.1f}", ha="center", va="bottom", color=INK, fontsize=8.5, bbox=box, zorder=5)
        ax.axvline(ref, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
        ax.text(ref, len(methods) - 0.35, f"PCA-FP16 full: {ref:.1f}", ha="center", va="top", color=INK2,
                fontsize=8, bbox=box, zorder=5)
        pad = (hi - lo) * 0.15 + 0.5
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([_label(m) for m in methods], color=INK)
    axes[0].set_ylim(len(methods) - 0.1, -0.7)
    fig.suptitle("Frozen recipes on unseen datasets at 64 KiB: AUPRO@5 (%)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12, color=INK)
    fig.tight_layout()
    _save(fig, out, "fig3_external_64k")


def footprint(tables: Path, out: Path) -> None:
    rows = _read(tables / "multi_sku_footprint.csv")
    series = [c for c in rows[0] if c not in ("n_skus", "shared_backbone_mib")]
    keep = {"PCA-FP16 @ full rank": INK2, "Comp-INT8 @ 256 KiB": SLOT[2], "Comp-LDCT-GPTQ4 @ 64 KiB": SLOT[1]}
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    xs = [int(r["n_skus"]) for r in rows]
    for s in series:
        if s not in keep:
            continue
        ys = [float(r[s]) for r in rows]
        ax.plot(xs, ys, color=keep[s], linewidth=2, zorder=3)
        ax.scatter(xs, ys, s=40, color=keep[s], edgecolors=SURFACE, linewidths=2, zorder=4)
        m, b = s.split(" @ ")
        ax.text(xs[-1] * 1.25, ys[-1], f"{_label(m)} @ {b}\n{ys[-1]:,.0f} MiB", va="center", color=INK, fontsize=9.5)
    bb = float(rows[0]["shared_backbone_mib"])
    ax.axhline(bb, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(1, bb * 0.95, f"shared DINOv2 backbone: {bb:.0f} MiB", color=INK2, fontsize=9.5, va="top")
    ax.set_ylim(95, 13000)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{x:,}" for x in xs])
    ax.yaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000, 10000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["100", "300", "1,000", "3,000", "10,000"])
    ax.set_xlim(0.8, 5000 * 9)
    ax.set_xlabel("Number of product types (SKUs), log scale")
    ax.set_ylabel("Total memory incl. backbone (MiB), log scale")
    last = rows[-1]
    ours, ref = float(last["Comp-LDCT-GPTQ4 @ 64 KiB"]), float(last["PCA-FP16 @ full rank"])
    ax.set_title(f"Serving {int(last['n_skus']):,} product types: {ours:,.0f} MiB instead of {ref / 1024:.1f} GiB")
    ax.grid(axis="x", visible=False)
    _save(fig, out, "fig4_multi_sku_footprint")


def headroom(out: Path, ceiling: list[dict]) -> None:
    """Stage 9: proposed INT4 codec vs the unquantized oracle with the same columns, per budget."""
    series = [("comp_int8", "Comp-INT8", SLOT[2], "s"), ("comp_ldct_rtn4", "Comp-LDCT-RTN4", SLOT[3], "D"),
              ("comp_ldct_gptq4", "Comp-LDCT-GPTQ4", SLOT[1], "o"), ("comp_fp32_oracle", "Comp-FP32 oracle (same columns)", INK, "|")]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    rows = list(reversed(ceiling))
    for y, r in enumerate(rows):
        lo = min(r[k] for k, *_ in series)
        ax.plot([lo, r["comp_fp32_oracle"]], [y, y], color=GRID, linewidth=2, zorder=1)
    for key, name, color, marker in series:
        xs = [r[key] for r in rows]
        if marker == "|":
            ax.scatter(xs, range(len(rows)), s=260, marker="|", color=color, linewidths=2.5, zorder=5, label=name)
        else:
            ax.scatter(xs, range(len(rows)), s=70, marker=marker, color=color, edgecolors=SURFACE, linewidths=2,
                       zorder=4, label=_label(name))
    for y, r in enumerate(rows):
        right = max(r["comp_fp32_oracle"], r["comp_ldct_gptq4"])
        ax.text(right + 0.45, y, f"gap {r['headroom_pp']:+.2f} pp", va="center", color=INK, fontsize=9.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['budget'][:-1]} KiB" for r in rows], color=INK)
    ax.set_xlim(65, 87.5)
    ax.set_xlabel("AUPRO@5 on Dev-27 (%)")
    ax.set_title("Little left to gain: GPTQ 4-bit is within 0.2 pp of the unquantized oracle")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9, ncol=4, handletextpad=0.4)
    _save(fig, out, "fig5_quantization_headroom")


def make_all(out: Path, dev: list[dict], facts: dict | None = None) -> None:
    """Write all figures to <out>/figures; reads the tables already written to <out>/tables."""
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    tables = out / "tables"
    rate_quality(figs, dev)
    dot_plot_64k(figs, dev)
    external(tables, figs)
    footprint(tables, figs)
    if facts:
        headroom(figs, facts["stage9"]["ceiling"])
