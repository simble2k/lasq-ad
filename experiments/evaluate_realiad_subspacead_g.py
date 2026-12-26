"""Consolidate Real-IAD SubspaceAD-G compression checkpoints and run exact statistical tests.

Matches the Real-IAD class-level evaluation protocol in ``results/tables/sota_lowmem_comparison.md``:
  - Classes (N=30) are treated as the independent unit.
  - 10,000 bootstrap resamples over classes for 95% CI.
  - Two-sided Wilcoxon signed-rank test on per-class differences + Holm-Bonferroni correction.
  - EQUIV requires the 95% CI to lie inside [-0.50, +0.50] pp; otherwise WIN / LOSS require
    95% CI excluding 0 and Holm-adjusted p < 0.05.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.stats import wilcoxon


def _ensure_repo_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


_ensure_repo_on_path()

from experiments.datasets.realiad import REALIAD_CATEGORIES  # noqa: E402
from lasq_ad.stats import holm_bonferroni_adjust  # noqa: E402

REALIAD_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("Comp-LDCT-GPTQ4_full_vs_FP32_ref", "Comp-LDCT-GPTQ4_full", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_512k_vs_FP32_ref", "Comp-LDCT-GPTQ4_512k", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_256k_vs_FP32_ref", "Comp-LDCT-GPTQ4_256k", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_128k_vs_FP32_ref", "Comp-LDCT-GPTQ4_128k", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_64k_vs_FP32_ref", "Comp-LDCT-GPTQ4_64k", "SubspaceAD-G-FP32"),
    ("Comp-LDCT-GPTQ4_full_vs_PCA-FP16", "Comp-LDCT-GPTQ4_full", "PCA-FP16_full"),
    ("Comp-LDCT-GPTQ4_256k_vs_PCA-LDCT-GPTQ4_256k", "Comp-LDCT-GPTQ4_256k", "PCA-LDCT-GPTQ4_256k"),
    ("Comp-LDCT-GPTQ4_256k_vs_RTN4_256k", "Comp-LDCT-GPTQ4_256k", "Comp-LDCT-RTN4_256k"),
    ("Comp-LDCT-GPTQ4_256k_vs_Oracle_256k", "Comp-LDCT-GPTQ4_256k", "Comp-Oracle-FP32_256k"),
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def _format_csv(rows: list[dict[str, Any]], fields: list[str]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def class_level_wilcoxon_bootstrap(
    diffs: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Exact Real-IAD protocol: 10,000-resample class bootstrap + two-sided Wilcoxon signed-rank."""
    d = np.asarray(diffs, dtype=np.float64)
    n = int(d.size)
    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, size=(n_resamples, n)).mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    nonzero = d[np.abs(d) > 1e-12]
    if nonzero.size == 0:
        p_val = 1.0
    else:
        try:
            _, p_raw = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_raw)
        except Exception:
            p_val = 1.0

    return {
        "diff_pp": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_wilcoxon": p_val,
        "classes_won": int(np.sum(d > 0.0)),
        "n_classes": n,
    }


def merge_checkpoints_to_reports(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    n_bootstrap: int = 10000,
    equiv_margin_pp: float = 0.50,
) -> list[Path]:
    """Consolidate all ``realiad__*.json`` checkpoints in ``ckpt_dir`` into CSV + Markdown reports."""
    from experiments.run_subspacead_g_realiad import REALIAD_ARM_SPECS, REALIAD_SUBSPACEAD_G_REF  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpts_by_cat: dict[str, dict[str, Any]] = {}
    for p in sorted(ckpt_dir.glob("realiad__*.json")):
        ck = json.loads(p.read_text(encoding="utf-8"))
        ckpts_by_cat[ck["category"]] = ck

    if not ckpts_by_cat:
        raise FileNotFoundError(f"No realiad__*.json checkpoints found in {ckpt_dir}")

    present = sorted(ckpts_by_cat.keys())
    missing = [c for c in REALIAD_CATEGORIES if c not in ckpts_by_cat]
    print(
        f"Found {len(present)}/30 Real-IAD categories. Missing: {missing if missing else 'NONE (COMPLETE 30/30!)'}",
        flush=True,
    )

    # 1) Consolidated RFC-4180 per-class CSV
    all_rows: list[dict[str, Any]] = []
    for cat in present:
        ck = ckpts_by_cat[cat]
        for spec in REALIAD_ARM_SPECS:
            if spec["arm"] in ck["rows"]:
                row = dict(ck["rows"][spec["arm"]])
                if str(row.get("blocks", "")) == "22,23,24,25,26,27,28":
                    row["blocks"] = "22-28"
                all_rows.append(row)

    if not all_rows:
        raise ValueError(f"No arm rows found in {len(ckpts_by_cat)} checkpoints")

    p_per_class = out_dir / "realiad_subspacead_g_per_class.csv"
    fields = [k for k in all_rows[0].keys() if k != "shard"]
    _atomic_write_text(p_per_class, _format_csv(all_rows, fields))

    # 2) Summary table across completed classes
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_arm[r["arm"]].append(r)

    fp32_mean_aupro5 = float(np.mean([r["aupro5"] for r in by_arm["SubspaceAD-G-FP32"]]))
    ref_subset = [REALIAD_SUBSPACEAD_G_REF[c]["aupro5"] for c in present if c in REALIAD_SUBSPACEAD_G_REF]
    ref_mean_aupro5 = float(np.mean(ref_subset)) if ref_subset else float("nan")

    summary_rows: list[dict[str, Any]] = []
    for spec in REALIAD_ARM_SPECS:
        arm = spec["arm"]
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        aupro5 = float(np.mean([x["aupro5"] for x in rs]))
        summary_rows.append({
            "arm": arm,
            "group": spec["group"],
            "budget": spec["budget"],
            "n_classes": len(rs),
            "shared_mib": round(float(np.mean([x["shared_mib"] for x in rs])), 1),
            "raw_kib": round(float(np.mean([x["raw_kib"] for x in rs])), 2),
            "zip_kib": round(float(np.mean([x["zip_kib"] for x in rs])), 2),
            "compression_vs_fp32": round(float(np.mean([x["compression_vs_fp32"] for x in rs])), 2),
            "m_cols": round(float(np.mean([x["m_cols"] for x in rs])), 1),
            "aupro5": round(aupro5, 2),
            "delta_vs_fp32_pp": round(aupro5 - fp32_mean_aupro5, 2),
            "aupro30": round(float(np.mean([x["aupro30"] for x in rs])), 2),
            "pixel_ap": round(float(np.mean([x["pixel_ap"] for x in rs])), 2),
            "pixel_auroc": round(float(np.mean([x["pixel_auroc"] for x in rs])), 2),
            "image_auroc": round(float(np.mean([x["image_auroc"] for x in rs])), 2),
            "load_ms": round(float(np.mean([x["load_ms"] for x in rs])), 2),
        })

    p_sum_csv = out_dir / "realiad_subspacead_g_summary.csv"
    _atomic_write_text(p_sum_csv, _format_csv(summary_rows, list(summary_rows[0].keys())))

    p_sum_md = out_dir / "realiad_subspacead_g_summary.md"
    md = [
        f"# Real-IAD ({len(present)}/30 classes): Compressing SubspaceAD-G (DINOv2-G/14, 672 px, blocks 22–28)",
        "",
        f"- Uncompressed parity check on these {len(present)} classes: our `SubspaceAD-G-FP32` = **{fp32_mean_aupro5:.2f}** vs recorded `sota_lowmem` `SubspaceAD-G` = **{ref_mean_aupro5:.2f}** (Δ = {fp32_mean_aupro5 - ref_mean_aupro5:+.2f} pp).",
        f"- Missing classes: {', '.join(missing) if missing else 'None (all 30/30 complete)'}.",
        "",
        "| Arm | Budget | Raw KiB | Comp. vs FP32 | Cols | AUPRO@5 | Δ vs FP32 (pp) | AUPRO@30 | Pixel AP | Pixel AUROC | I-AUROC | Load ms |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        md.append(
            f"| `{r['arm']}` | {r['budget']} | {r['raw_kib']:.1f} | {r['compression_vs_fp32']:.1f}× | {r['m_cols']:.0f} | "
            f"**{r['aupro5']:.2f}** | {r['delta_vs_fp32_pp']:+.2f} | {r['aupro30']:.2f} | "
            f"{r['pixel_ap']:.2f} | {r['pixel_auroc']:.2f} | {r['image_auroc']:.2f} | {r['load_ms']:.2f} |"
        )
    _atomic_write_text(p_sum_md, "\n".join(md) + "\n")

    # 3) Class-level bootstrap + Wilcoxon + Holm contrasts (matching sota_lowmem_comparison.md protocol)
    c_rows: list[dict[str, Any]] = []
    for name, a, b in REALIAD_CONTRASTS:
        diffs = [
            float(ckpts_by_cat[c]["rows"][a]["aupro5"]) - float(ckpts_by_cat[c]["rows"][b]["aupro5"])
            for c in present
            if a in ckpts_by_cat[c]["rows"] and b in ckpts_by_cat[c]["rows"]
        ]
        if not diffs:
            continue
        st = class_level_wilcoxon_bootstrap(np.asarray(diffs), n_resamples=n_bootstrap)
        c_rows.append({"contrast": name, "arm_a": a, "arm_b": b, **st})

    p_con_csv = out_dir / "realiad_subspacead_g_contrasts.csv"
    p_con_md = out_dir / "realiad_subspacead_g_contrasts.md"
    if c_rows:
        p_holm = holm_bonferroni_adjust({r["contrast"]: r["p_wilcoxon"] for r in c_rows})
        for r in c_rows:
            ph = float(p_holm[r["contrast"]])
            r["p_holm"] = ph
            lo, hi = r["ci95_lo"], r["ci95_hi"]
            if lo >= -equiv_margin_pp and hi <= equiv_margin_pp:
                r["verdict"] = "EQUIV"
            elif lo > 0.0 and ph < 0.05:
                r["verdict"] = "WIN"
            elif hi < 0.0 and ph < 0.05:
                r["verdict"] = "LOSS"
            else:
                r["verdict"] = "INCONC"

        c_fields = [
            "contrast", "arm_a", "arm_b", "n_classes", "diff_pp", "ci95_lo", "ci95_hi",
            "classes_won", "p_wilcoxon", "p_holm", "verdict",
        ]
        c_fmt = [
            {k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in c_fields}
            for r in c_rows
        ]
        _atomic_write_text(p_con_csv, _format_csv(c_fmt, c_fields))

        cmd = [
            f"# Real-IAD ({len(present)}/30 classes) — Statistical Contrasts (AUPRO@5, Class-Level Bootstrap + Wilcoxon + Holm)",
            "",
            "| Contrast | Δ (pp) | 95% Boot CI | Classes Won | p (Wilcoxon, Holm) | Verdict (±0.50 pp) |",
            "| :--- | ---: | :---: | :---: | ---: | :---: |",
        ]
        for r in c_rows:
            p_str = "< 0.0001" if r["p_holm"] < 0.0001 else f"{r['p_holm']:.4f}"
            cmd.append(
                f"| `{r['contrast']}` | {r['diff_pp']:+.2f} | [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}] | "
                f"{r['classes_won']}/{r['n_classes']} | {p_str} | **{r['verdict']}** |"
            )
        _atomic_write_text(p_con_md, "\n".join(cmd) + "\n")

    return [p_per_class, p_sum_csv, p_sum_md, p_con_csv, p_con_md]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Consolidate Real-IAD SubspaceAD-G checkpoints into summary & contrast reports.")
    p.add_argument("--ckpt-dir", default=str(here / "results" / "checkpoints"), help="Checkpoint directory containing realiad__*.json")
    p.add_argument("--out-dir", default=str(here / "results"), help="Output directory for consolidated CSV/MD reports")
    p.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples (default: 10000)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    outputs = merge_checkpoints_to_reports(Path(args.ckpt_dir), Path(args.out_dir), n_bootstrap=args.bootstrap)
    for p in outputs:
        if p.suffix == ".md" and p.is_file():
            print("\n" + "=" * 80)
            print(p.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
