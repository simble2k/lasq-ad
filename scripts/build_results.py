"""Build every presentation table (and figure) from the raw experiment files in data/.

    python scripts/build_results.py           # (re)write results/
    python scripts/build_results.py --check   # fail if results/ is not up to date

Only the Python standard library is needed for the tables; figures need matplotlib.
Every legacy experiment label is translated with lasq_ad.naming.parse_legacy, so
the outputs only use the technique-chain names (see NAMING.md).

Aggregation rules (same as the original repository):
  * Dev-27 = 15 MVTec AD + 12 VisA classes; "equal-dataset macro"
    = 0.5 * mean(MVTec AD classes) + 0.5 * mean(VisA classes).
  * Other datasets: plain mean over the classes of that dataset (and subset).
  * KiB = 1024 bytes of the serialized per-class bank, averaged the same way.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import filecmp
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lasq_ad.naming import METHOD_BY_NAME, ROLE_ORDER, parse_legacy  # noqa: E402

DATA = REPO / "data"
BUDGET_ORDER = ["floor_3k", "floor_6k", "16k", "32k", "64k", "128k", "256k", "512k", "full", "full_1156k"]
DATASET_LABEL = {
    "dev27": "Dev-27 (MVTec AD + VisA)",
    "mvtec_ad": "MVTec AD", "visa": "VisA", "mpdd": "MPDD", "mvtec_loco": "MVTec LOCO",
    "mvtec_ad2": "MVTec AD 2", "btad": "BTAD", "kolektorsdd2": "KolektorSDD2",
}

# ============================================================================ helpers


FILES_READ: set[str] = set()  # data files used by the build (checked by tests/test_data_usage.py)


def read_csv(rel: str) -> list[dict]:
    FILES_READ.add(rel)
    with open(DATA / rel, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(rel: str):
    FILES_READ.add(rel)
    return json.loads((DATA / rel).read_text(encoding="utf-8"))


def fnum(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def mean(xs) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else math.nan


def eq_macro(rows: list[dict], col: str) -> float:
    """Equal-dataset macro over Dev-27 rows (copied rule from verify_repo_integrity.eq_macro)."""
    by_ds: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = fnum(r.get(col))
        if not math.isnan(v):
            by_ds[r["dataset"]].append(v)
    mv, vi = by_ds.get("mvtec_ad", []), by_ds.get("visa", [])
    if mv and vi:
        return 0.5 * (sum(mv) / len(mv) + sum(vi) / len(vi))
    return mean([x for vs in by_ds.values() for x in vs])


def budget_key(b: str) -> int:
    return BUDGET_ORDER.index(b) if b in BUDGET_ORDER else len(BUDGET_ORDER)


def budget_label(b: str) -> str:
    if b in ("full", "full_1156k"):
        return "full rank"
    if b.startswith("floor_"):
        return "fixed"
    if b.endswith("k") and b[:-1].isdigit():
        return f"{b[:-1]} KiB"
    return b


def role_of(method: str) -> str:
    if method.endswith("-noQR"):
        return "control"  # the QR-off variant is a control even when its base method is ours
    return METHOD_BY_NAME[method].role


def display(method: str) -> str:
    return method + (" ★" if role_of(method) == "ours" else "")


def r2(x: float, nd: int = 2) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def signed(x: float, nd: int = 2) -> str:
    return "" if math.isnan(x) else f"{x:+.{nd}f}"


def annotate(rows: list[dict], label_col: str = "arm", budget_col: str | None = "budget") -> list[dict]:
    """Add method / budget / scales / backbone / blocks / variant columns from a legacy label."""
    out = []
    for r in rows:
        try:
            p = parse_legacy(r[label_col], backbone=r.get("backbone") or None)
        except ValueError:
            continue  # explicitly excluded legacy label
        rr = dict(r)
        rr["method"] = p.label
        rr["budget_n"] = (r.get(budget_col) if budget_col else "") or p.budget
        rr["scales"], rr["backbone_n"], rr["blocks"], rr["variant"] = p.scales, p.backbone, p.blocks, p.variant
        out.append(rr)
    return out


class Writer:
    def __init__(self, out: Path):
        self.out = out
        (out / "tables").mkdir(parents=True, exist_ok=True)
        (out / "per_class").mkdir(parents=True, exist_ok=True)
        self.index: list[tuple[str, str]] = []

    def csv(self, sub: str, name: str, rows: list[dict], columns: list[str]) -> None:
        with open(self.out / sub / f"{name}.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in columns})

    def md(self, name: str, title: str, header: list[str], body: list[list[str]], notes: list[str]) -> None:
        lines = [f"# {title}", ""]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(" :--- " if i == 0 else " ---: " for i in range(len(header))) + "|")
        for row in body:
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")
        (self.out / "tables" / f"{name}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
        self.index.append((name, title))

    def md_sections(
        self,
        name: str,
        title: str,
        intro: list[str],
        sections: list[tuple[str, list[str], list[list[str]], list[str]]],
        notes: list[str] | None = None,
    ) -> None:
        lines = [f"# {title}", ""]
        for p in intro:
            lines.append(p)
            lines.append("")
        for heading, header, body, sec_notes in sections:
            lines.append(f"## {heading}")
            lines.append("")
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "|".join(" :--- " if i == 0 else " ---: " for i in range(len(header))) + "|")
            for row in body:
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")
            for n in sec_notes:
                lines.append(f"- {n}")
            if sec_notes:
                lines.append("")
        if notes:
            lines.append("## Notes")
            lines.append("")
            for n in notes:
                lines.append(f"- {n}")
            lines.append("")
        (self.out / "tables" / f"{name}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
        self.index.append((name, title))


# ============================================================================ contrasts

VERDICT_MAP = {"WIN": "WIN", "LOSS": "LOSS", "EQUIV": "EQUIV", "EQUIVALENT": "EQUIV", "INCONCLUSIVE": "INCONC"}
KEY_ALIASES = {
    "top_c1": "top_left_dct_rtn", "top_s1": "top_left_dct_s1", "top_s2": "top_left_dct_s2",
    "top_fp32_sr": "top_fp32_same_rank", "S2_wminor": "S2_weighted_minor_lw",
    "full_mahal_lw": "full_mahalanobis_lw", "rp_pca_orig": "rp_pca_fp16", "rp_pca_tight": "rp_pca_tight_fp16",
    "rp_pca": "rp_pca_fp16", "single": "single_784_S2",
}
PQ_K_FOR_BUDGET = {"64k": "coreset_pq_K16", "128k": "coreset_pq_K32", "256k": "coreset_pq_K64"}


def verdict_of(rec: dict, lo: float, hi: float) -> str:
    raw = rec.get("verdict_050") or rec.get("verdict_050pp") or rec.get("verdict") or ""
    if raw:
        return VERDICT_MAP[raw.split()[0]]
    if lo > 0.5:
        return "WIN"
    if hi < -0.5:
        return "LOSS"
    if lo >= -0.5 and hi <= 0.5:
        return "EQUIV"
    return "INCONC"


def parse_key(key: str) -> tuple[str, str, str, str]:
    """Bootstrap key (e.g. 'S2_64k', 'h2_256__top_int8', 'm1_64k__int4_dct_left') -> (method, budget, scales, variant)."""
    if key.startswith("m3_") and "__" in key:
        parts = key.split("__")
        budget = parts[0].split("_", 1)[1]
        alloc_map = {
            "equal_50_50": "equal 50/50 split",
            "spectral_optimal": "spectral-optimal split",
            "fusion_40_60": "fusion 40/60 split",
            "rank_proportional": "rank-proportional split",
        }
        alloc = alloc_map.get(parts[1], parts[1])
        strat = parts[2] if len(parts) > 2 else ""
        variant = f"{alloc}, {strat}" if strat else alloc
        return "Comp-DCT2D-RTN4", budget, "392+784", variant
    budget = ""
    stem = key
    if stem.startswith("mech_"):
        stem = stem[5:]
    if "__" in stem:
        pre, stem = stem.split("__", 1)
        if pre.startswith("m"):
            budget = pre.split("_", 1)[1]
        elif pre == "h1":
            budget = "full"
        elif pre.startswith("h2_") or pre.startswith("h4_"):
            budget = pre.split("_", 1)[1] + "k"
    for b in ("_16k", "_32k", "_64k", "_128k", "_256k", "_512k", "_full"):
        if stem.endswith(b):
            stem, budget = stem[: -len(b)], b[1:]
            break
    if stem in KEY_ALIASES:
        stem = KEY_ALIASES[stem]
    if stem == "coreset_pq":
        stem = PQ_K_FOR_BUDGET[budget]
    if stem in ("adaptive_int8", "top_int8", "top_fp16", "adaptive_int4_dct", "adaptive_int4_raw"):
        stem = f"{stem}_{budget or 'full'}"
    p = parse_legacy(stem)
    return p.label, budget or p.budget, p.scales, p.variant


def with_scales(method: str, scales: str, variant: str = "") -> str:
    out = method if scales == "392+784" else f"{method} [{scales} only]"
    return f"{out} ({variant})" if variant else out


def contrast_row(
    source: str,
    dataset: str,
    subset: str,
    metric: str,
    rec: dict,
    ka: str,
    kb: str,
    *,
    use_bonf_k3: bool = False,
    bonf_superiority: bool = False,
) -> dict:
    ma, ba, sa, va = parse_key(ka)
    mb, bb, sb, vb = parse_key(kb)
    cid = rec.get("contrast") or rec.get("pair") or ""
    if source == "Stage 8 (Table 8)" and cid.startswith("MECH_"):
        source = "Stage 8 mechanism"
    delta = fnum(rec.get("dev_equal_macro_mean_pp", rec.get("dev_delta_pp", rec.get("delta_mean_pp", rec.get("boot_mean_pp")))))
    if use_bonf_k3 and "bonf_k3_low_pp" in rec:
        lo = fnum(rec["bonf_k3_low_pp"])
        hi = fnum(rec["bonf_k3_high_pp"])
        ci_type = "Bonferroni k=3"
    else:
        lo = fnum(rec.get("ci95_low_pp", rec.get("dev_ci95_low_pp")))
        hi = fnum(rec.get("ci95_high_pp", rec.get("dev_ci95_high_pp")))
        ci_type = "95% bootstrap"
    if bonf_superiority:
        verdict = "WIN" if lo > 0.0 else ("LOSS" if hi < 0.0 else "INCONC")
    else:
        verdict = verdict_of(rec, lo, hi)
    return {
        "source": source, "dataset": dataset, "subset": subset, "metric": metric,
        "method_a": ma, "scales_a": sa, "variant_a": va, "budget_a": ba,
        "method_b": mb, "scales_b": sb, "variant_b": vb, "budget_b": bb,
        "delta_pp": r2(delta, 3), "ci_low_pp": r2(lo, 3), "ci_high_pp": r2(hi, 3),
        "ci_type": ci_type,
        "verdict": verdict,
        "source_contrast_id": cid,
    }


def build_contrasts() -> list[dict]:
    rows: list[dict] = []
    for rec in read_json("dev27/stage8_dev27_bootstrap.json"):
        rows.append(contrast_row("Stage 8 (Table 8)", "dev27", "", "AUPRO@5", rec, rec["key_a"], rec["key_b"]))
    for rec in read_json("dev27/stage8c_dev27_rp_pca_bootstrap.json"):
        rows.append(contrast_row("Stage 8C", "dev27", "", "AUPRO@5", rec, rec["key_a"], rec["key_b"]))
    for rec in read_json("dev27/stage1_bootstrap_verdicts_v2_fixed.json"):
        rows.append(contrast_row("Stage 1", "dev27", "", "AUPRO@5", rec, rec["key_a"], rec["key_b"]))
    for rec in read_json("dev27/stage7_dev27_bootstrap.json").values():
        rows.append(contrast_row("Stage 7", "dev27", "", "AUPRO@5", rec, rec["tag_a"], rec["tag_b"]))
    for rec in read_json("mechanism/stage6_bootstrap_verdicts.json"):
        if rec["key_a"].startswith(("m1_", "m3_")):
            rows.append(contrast_row("Stage 6", "dev27", "", "AUPRO@5", rec, rec["key_a"], rec["key_b"]))
    for rec in read_json("holdouts/stage4_blind_bootstrap_verdicts.json"):
        rows.append(contrast_row("Stage 4 (blind)", rec["dataset"], rec["subset"], "AUPRO@5", rec, rec["model_a"], rec["model_b"]))
    kolektor_primary = set(read_json("protocol/stage8_blind_lock_manifest.json")["confirmatory_family_kolektor"])
    for rec in read_json("external/kolektorsdd2_bootstrap.json"):
        is_primary = rec["contrast"] in kolektor_primary
        src = "Stage 8 (pre-locked, K=3)" if is_primary else "Stage 8 (pre-locked, secondary)"
        rows.append(
            contrast_row(
                src, "kolektorsdd2", "", "AUPRO@5", rec, rec["key_a"], rec["key_b"],
                use_bonf_k3=is_primary, bonf_superiority=is_primary,
            )
        )
    for rec in read_json("external/stage8c_external_small_aupro_bootstrap.json"):
        ds, sub = rec["dataset"].split("/")
        metric = {"aupro_05_pct": "AUPRO@5", "small_aupro_05_pct": "Small-AUPRO@5"}[rec["metric"]]
        rows.append(contrast_row("Stage 8C", ds, sub, metric, rec, rec["tag_a"], rec["tag_b"]))
    return rows


# ============================================================================ tables

METRICS = [
    ("kib", "raw_kib"), ("aupro5", "aupro_05_pct"), ("aupro30", "aupro_30_pct"),
    ("small_aupro5", "small_aupro_05_pct"), ("pixel_ap", "pixel_ap_pct"), ("image_auroc", "image_auroc_pct"),
]


def dev27_rows() -> list[dict]:
    """Equal-dataset macros on Dev-27 for every method x scales x budget."""
    sources = [
        ("dev27/stage8_table8_dev27.csv", "Stage 8 Table 8", lambda r: True),
        ("dev27/stage8c_dev27_rp_pca_tight.csv", "Stage 8C", lambda r: r["arm"] == "rp_pca_tight_fp16"),
    ]
    out = []
    for rel, src, keep in sources:
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for r in annotate([r for r in read_csv(rel) if keep(r)]):
            groups[(r["method"], r["scales"], r["budget_n"])].append(r)
        for (method, scales, budget), rs in groups.items():
            row = {"role": role_of(method), "method": method, "scales": scales, "budget": budget, "source": src,
                   "n_classes": len(rs)}
            for name, col in METRICS:
                row[name] = eq_macro(rs, col)
            row["aupro5_mvtec"] = mean([fnum(x["aupro_05_pct"]) for x in rs if x["dataset"] == "mvtec_ad"])
            row["aupro5_visa"] = mean([fnum(x["aupro_05_pct"]) for x in rs if x["dataset"] == "visa"])
            out.append(row)
    # PCA-INT8 at two scales was run in Stage 1 (same protocol) and is not part of Table 8.
    groups = defaultdict(list)
    for r in annotate(read_csv("dev27/stage1_h1_h2.csv"), label_col="tag", budget_col=None):
        if r["method"] == "PCA-INT8" and r["group"] in ("H1", "H2_64k", "H2_128k", "H2_256k"):
            groups[(r["method"], r["budget_n"])].append(r)
    for (method, budget), rs in groups.items():
        row = {"role": role_of(method), "method": method, "scales": "392+784", "budget": budget,
               "source": "Stage 1", "n_classes": len(rs)}
        for name, col in METRICS:
            row[name] = eq_macro(rs, col)
        row["aupro5_mvtec"] = mean([fnum(x["aupro_05_pct"]) for x in rs if x["dataset"] == "mvtec_ad"])
        row["aupro5_visa"] = mean([fnum(x["aupro_05_pct"]) for x in rs if x["dataset"] == "visa"])
        out.append(row)
    out.sort(key=lambda r: (ROLE_ORDER.index(r["role"]), r["method"], r["scales"], budget_key(r["budget"])))
    return out


def fmt_rows(rows: list[dict], cols: list[str], nd: int = 2) -> list[dict]:
    res = []
    for r in rows:
        rr = dict(r)
        for c in cols:
            if isinstance(rr.get(c), float):
                rr[c] = r2(rr[c], nd)
        res.append(rr)
    return res


def write_dev27(w: Writer, dev: list[dict], contrasts: list[dict]) -> dict:
    cols = ["role", "method", "scales", "budget", "kib", "aupro5", "aupro5_mvtec", "aupro5_visa", "aupro30",
            "small_aupro5", "pixel_ap", "image_auroc", "n_classes", "source"]
    w.csv("tables", "dev27_all_methods", fmt_rows(dev, cols, 3), cols)
    idx = {(r["method"], r["scales"], r["budget"]): r for r in dev}

    # ---- the 64 KiB slide table
    boot = {(c["method_a"], c["budget_a"], c["method_b"], c["budget_b"]): c for c in contrasts
            if c["dataset"] == "dev27" and c["source"] in ("Stage 8 (Table 8)", "Stage 8C", "Stage 8 mechanism")
            and c["scales_a"] == c["scales_b"] == "392+784" and c["variant_a"] == c["variant_b"] == ""}
    ref = ("Comp-LDCT-GPTQ4", "64k")
    order = ["Comp-LDCT-GPTQ4", "Comp-INT8", "Comp-LDCT-RTN4", "Comp-LDCT-GPTQ4-EigW", "Comp-FP32", "Comp-FP16",
             "PCA-LDCT-GPTQ4", "PCA-LDCT-Clip4", "PCA-LDCT-RTN4", "PCA-FP16", "PCA-FP32", "RP-PCA-Tight-FP16",
             "RP-PCA-FP16", "Coreset-PQ16-1NN", "Coreset-INT8-1NN"]
    body = []
    for m in order:
        r = idx.get((m, "392+784", "64k"))
        if r is None:
            continue
        c = None if m == ref[0] else boot.get((ref[0], ref[1], m, "64k"))
        diff = "" if m == ref[0] else signed(idx[(ref[0], "392+784", "64k")]["aupro5"] - r["aupro5"])
        ci = f"[{c['ci_low_pp']}, {c['ci_high_pp']}] {c['verdict']}" if c else ""
        kib = "n/a (oracle)" if r["kib"] == 0 else r2(r["kib"])
        body.append([display(m), kib, r2(r["aupro5"]), r2(r["aupro5_mvtec"]), r2(r["aupro5_visa"]),
                     r2(r["small_aupro5"]), r2(r["pixel_ap"]), r2(r["image_auroc"]), diff, ci])
    r = idx[("Comp-LDCT-GPTQ4", "784", "64k")]
    c = next((c for c in contrasts if c["source_contrast_id"] == "T8_64k_S2_vs_SingleScaleS2"), None)
    body.insert(1, [display("Comp-LDCT-GPTQ4") + " [784 only]", r2(r["kib"]), r2(r["aupro5"]), r2(r["aupro5_mvtec"]),
                    r2(r["aupro5_visa"]), r2(r["small_aupro5"]), r2(r["pixel_ap"]), r2(r["image_auroc"]),
                    signed(idx[(ref[0], "392+784", "64k")]["aupro5"] - r["aupro5"]),
                    f"[{c['ci_low_pp']}, {c['ci_high_pp']}] {c['verdict']}" if c else ""])
    for m, b in (("Mahalanobis-LW", "full_1156k"), ("DiagGauss-LW", "floor_6k"), ("MeanOnly", "floor_3k")):
        r = idx[(m, "392+784", b)]
        c = boot.get((ref[0], ref[1], m, ""))
        body.append([display(m) + f" ({r2(r['kib'], 0)} KiB)", r2(r["kib"]), r2(r["aupro5"]), r2(r["aupro5_mvtec"]),
                     r2(r["aupro5_visa"]), r2(r["small_aupro5"]), r2(r["pixel_ap"]), r2(r["image_auroc"]),
                     signed(idx[(ref[0], "392+784", "64k")]["aupro5"] - r["aupro5"]),
                     f"[{c['ci_low_pp']}, {c['ci_high_pp']}] {c['verdict']}" if c else ""])
    w.md("dev27_64k", "Dev-27 at a 64 KiB per-class budget (main comparison)",
         ["Method", "KiB", "AUPRO@5", "MVTec AD", "VisA", "Small-AUPRO@5", "Pixel AP", "I-AUROC",
          "Ours minus method (pp)", "95% CI, verdict"],
         body,
         ["All values are equal-dataset macros (0.5 x MVTec AD + 0.5 x VisA) in %, KiB = serialized bank per class.",
          "Two input scales (392 + 784) unless noted; source: Stage 8 Table 8 (NVIDIA L4, batch 8) and Stage 8C for RP-PCA-Tight.",
          "CI = paired image-cluster bootstrap (10,000 resamples) of Comp-LDCT-GPTQ4 minus the method; "
          "verdict uses a +/-0.50 pp equivalence margin. The Comp-LDCT-RTN4 interval comes from the Stage 8 "
          "mechanism run of the same two banks.",
          "Comp-INT8 has no 64 KiB bootstrap in this run; see hypotheses_stage1.md and contrasts_dev27.md.",
          "The last three rows are fixed-size floors/ceilings shown for scale, not at 64 KiB."])

    # ---- rate-quality pivot
    budgets = ["16k", "32k", "64k", "128k", "256k", "full"]
    methods = ["Comp-LDCT-GPTQ4", "Comp-INT8", "Comp-LDCT-RTN4", "PCA-LDCT-GPTQ4", "PCA-INT8", "PCA-FP16",
               "RP-PCA-Tight-FP16", "Coreset-PQ16-1NN", "Coreset-PQ32-1NN", "Coreset-PQ64-1NN", "Coreset-INT8-1NN"]
    body = []
    for m in methods:
        cells = []
        for b in budgets:
            r = idx.get((m, "392+784", b))
            cells.append(f"{r2(r['aupro5'])} ({r2(r['kib'], 0)})" if r else "")
        if any(cells):
            body.append([display(m)] + cells)
    w.md("dev27_rate_quality", "Dev-27: AUPRO@5 (%) as the per-class byte budget shrinks",
         ["Method"] + [budget_label(b) for b in budgets], body,
         ["Cell = equal-dataset macro AUPRO@5 in %, with the measured bank size in KiB in parentheses.",
          "PCA-FP16 full rank (~1.7 MB per class) is the uncompressed reference.",
          "PCA-INT8 rows come from the Stage 1 run (same protocol); all other rows from Stage 8 Table 8 / 8C.",
          "Empty cell = not run at that budget."])

    # ---- full-rank fidelity
    fp16 = idx[("PCA-FP16", "392+784", "full")]
    body = []
    for m in ("PCA-FP16", "PCA-INT8", "Comp-INT8", "Comp-LDCT-GPTQ4", "Comp-LDCT-RTN4"):
        r = idx.get((m, "392+784", "full"))
        if r is None:
            continue
        body.append([display(m), r2(r["kib"]), f"{100 * (1 - r['kib'] / fp16['kib']):.1f}%", r2(r["aupro5"]),
                     signed(r["aupro5"] - fp16["aupro5"]), r2(r["pixel_ap"]), r2(r["image_auroc"])])
    w.md("dev27_full_rank", "Dev-27 at full rank: same detector, far fewer bytes",
         ["Method", "KiB", "Size saved vs PCA-FP16", "AUPRO@5", "Delta vs PCA-FP16 (pp)", "Pixel AP", "I-AUROC"], body,
         ["Full rank = every direction of the tau = 0.99 split is kept; storing the complement needs ~3-4x fewer columns.",
          "PCA-INT8 row: Stage 1 run; other rows: Stage 8 Table 8."])
    return idx


def write_contrasts(w: Writer, contrasts: list[dict]) -> None:
    cols = ["source", "dataset", "subset", "metric", "method_a", "scales_a", "variant_a", "budget_a", "method_b",
            "scales_b", "variant_b", "budget_b", "delta_pp", "ci_low_pp", "ci_high_pp", "ci_type", "verdict",
            "source_contrast_id"]
    w.csv("tables", "statistical_contrasts", contrasts, cols)

    def side(c, k):
        b = c[f"budget_{k}"]
        name = with_scales(display(c[f"method_{k}"]), c[f"scales_{k}"], c[f"variant_{k}"])
        return f"{name} @ {budget_label(b) if b else 'fixed'}"

    def rows_for(pred):
        return [[c["source"], DATASET_LABEL.get(c["dataset"], c["dataset"]) + (f" / {c['subset']}" if c["subset"] not in ("", "all") else ""),
                 c["metric"], side(c, "a"), side(c, "b"),
                 c["delta_pp"], f"[{c['ci_low_pp']}, {c['ci_high_pp']}]", c["verdict"]] for c in contrasts if pred(c)]

    header = ["Run", "Data", "Metric", "A", "B", "A - B (pp)", "CI", "Verdict"]
    notes = ["Paired image-cluster bootstrap, 10,000 resamples. Verdict with a +/-0.50 pp margin: "
             "WIN = CI above +0.50, LOSS = CI below -0.50, EQUIV = CI inside [-0.50, +0.50], INCONC otherwise."]
    w.md("contrasts_dev27", "Statistical contrasts on Dev-27 (development set)",
         header, rows_for(lambda c: c["dataset"] == "dev27"), notes)
    w.md("contrasts_holdouts", "Statistical contrasts on blind / external datasets",
         header, rows_for(lambda c: c["dataset"] != "dev27"),
         notes + ["Pre-registered KolektorSDD2 confirmatory rows (K=3) use the Bonferroni (k = 3) interval with a "
                  "superiority rule (WIN = CI above 0); secondary KolektorSDD2 rows use the 95% bootstrap interval "
                  "and the +/-0.50 pp margin.",
                  "Stage 4 sets were locked before evaluation (blind); KolektorSDD2 was pre-registered."])


def write_hypotheses(w: Writer, contrasts: list[dict]) -> None:
    """Stage 1 pre-registered hypotheses H1 / H2 / H4 on Dev-27 (the first INT8 / INT4 results)."""
    groups = defaultdict(list)
    for rel in ("dev27/stage1_h1_h2.csv", "dev27/stage1_h4_codecs.csv"):
        for r in annotate(read_csv(rel), label_col="tag", budget_col=None):
            if r["variant"] == "":
                groups[(r["method"], r["budget_n"])].append(r)
    val = {k: (eq_macro(rs, "aupro_05_pct"), eq_macro(rs, "raw_kib")) for k, rs in groups.items()}
    rows, body = [], []
    for c in contrasts:
        if c["source"] != "Stage 1":
            continue
        hyp = c["source_contrast_id"].split("_")[0]
        a = val.get((c["method_a"], c["budget_a"]), (math.nan, math.nan))
        b = val.get((c["method_b"], c["budget_b"]), (math.nan, math.nan))
        row = {"hypothesis": hyp, "method_a": c["method_a"], "budget_a": c["budget_a"], "kib_a": r2(a[1]),
               "aupro5_a": r2(a[0]), "method_b": c["method_b"], "budget_b": c["budget_b"], "kib_b": r2(b[1]),
               "aupro5_b": r2(b[0]), "delta_pp": c["delta_pp"], "ci_low_pp": c["ci_low_pp"],
               "ci_high_pp": c["ci_high_pp"], "verdict": c["verdict"]}
        rows.append(row)
        body.append([hyp, f"{display(c['method_a'])} @ {budget_label(c['budget_a'])}",
                     f"{display(c['method_b'])} @ {budget_label(c['budget_b'])}",
                     f"{row['aupro5_a']} ({r2(a[1], 0)} KiB)", f"{row['aupro5_b']} ({r2(b[1], 0)} KiB)",
                     c["delta_pp"], f"[{c['ci_low_pp']}, {c['ci_high_pp']}]", c["verdict"]])
    cols = list(rows[0])
    w.csv("tables", "hypotheses_stage1", rows, cols)
    w.md("hypotheses_stage1", "Pre-registered hypotheses H1 / H2 / H4 (Stage 1, Dev-27)",
         ["Hyp.", "A", "B", "A: AUPRO@5 (size)", "B: AUPRO@5 (size)", "A - B (pp)", "95% CI", "Verdict"], body,
         ["H1: at full rank, storing the complement in INT8 loses nothing against the PCA side.",
          "H2: under hard byte caps the complement keeps more useful directions than the PCA side.",
          "H4: a rotation before INT4 rounding (here the 2D DCT) is what makes 4-bit storage work.",
          "Stage 1 predates Comp-LDCT-GPTQ4; its successors are in dev27_64k.md. Values: equal-dataset macro, %.",
          "Delta = bootstrap mean of paired differences (may differ by ~0.01 pp from A - B of the rounded means)."])


def write_stage7(w: Writer, contrasts: list[dict]) -> None:
    """Stage 7: the pre-registered selection that promoted Comp-LDCT-GPTQ4 over the first INT4 codec."""
    groups = defaultdict(list)
    for r in annotate(read_csv("dev27/stage7_dev27_per_cat.csv")):
        groups[(r["method"], r["budget_n"])].append(r)
    rows = []
    for (m, b), rs in groups.items():
        rows.append({"role": role_of(m), "method": m, "budget": b, "kib": eq_macro(rs, "raw_kib"),
                     "aupro5": eq_macro(rs, "aupro_05_pct"), "pixel_ap": eq_macro(rs, "pixel_ap_pct"),
                     "image_auroc": eq_macro(rs, "image_auroc_pct"), "n_classes": len(rs), "source": "Stage 7 (batch 4)"})
    rows.sort(key=lambda r: (budget_key(r["budget"]), -r["aupro5"]))
    cols = ["role", "method", "budget", "kib", "aupro5", "pixel_ap", "image_auroc", "n_classes", "source"]
    w.csv("tables", "encoder_selection_stage7", fmt_rows(rows, cols, 3), cols)
    boot = {(c["method_a"], c["budget_a"], c["method_b"]): c for c in contrasts if c["source"] == "Stage 7"}
    body = []
    for r in rows:
        if r["budget"] not in ("64k", "full"):
            continue
        c = boot.get((r["method"], r["budget"], "Comp-DCT2D-RTN4"))
        body.append([display(r["method"]), budget_label(r["budget"]), r2(r["kib"]), r2(r["aupro5"]), r2(r["pixel_ap"]),
                     f"{c['delta_pp']} [{c['ci_low_pp']}, {c['ci_high_pp']}]" if c else ""])
    w.md("encoder_selection_stage7", "How the INT4 codec was chosen (Stage 7, Dev-27)",
         ["Method", "Budget", "KiB", "AUPRO@5", "Pixel AP", "vs Comp-DCT2D-RTN4: delta [95% CI]"], body,
         ["Pre-registered gates compared candidate INT4 codecs against the first one (Comp-DCT2D-RTN4); only "
          "Comp-LDCT-GPTQ4 passed all of them and was locked.",
          "This run used batch 4 on the L4 GPU; Stage 8 (batch 8) gives 83.27 for the same bank at 64 KiB.",
          "Comp-INT8-noQR = Comp-INT8 without the load-time QR (control)."])


def write_ablation(w: Writer) -> None:
    # Rotation x quantizer at 64 KiB (Stage 8 mechanism run)
    groups = defaultdict(list)
    for r in annotate(read_csv("mechanism/stage8_s2_mechanism_dev27.csv")):
        groups[(r["method"], r["variant"], r["budget_n"])].append(r)
    rows = []
    for (m, v, b), rs in groups.items():
        rows.append({"role": role_of(m), "method": m, "variant": v, "budget": b,
                     "kib": eq_macro(rs, "raw_kib"), "aupro5": eq_macro(rs, "aupro_05_pct"),
                     "small_aupro5": eq_macro(rs, "small_aupro_05_pct"), "pixel_ap": eq_macro(rs, "pixel_ap_pct"),
                     "sin_theta_max": eq_macro(rs, "sin_theta_max"), "source": "Stage 8 mechanism"})
    rows.sort(key=lambda r: (budget_key(r["budget"]), -r["aupro5"]))
    cols = ["role", "method", "variant", "budget", "kib", "aupro5", "small_aupro5", "pixel_ap", "sin_theta_max", "source"]
    w.csv("tables", "ablation_rotation_quantizer", fmt_rows(rows, cols, 3), cols)
    grid = {(r["method"], r["variant"]): r for r in rows if r["budget"] == "64k"}
    body = []
    for rot, prefix in (("none", "Comp-"), ("2D DCT", "Comp-DCT2D-"), ("left DCT", "Comp-LDCT-")):
        cells = []
        for q in ("RTN4", "Clip4", "GPTQ4"):
            r = grid.get((prefix + q, ""))
            cells.append(f"{r2(r['aupro5'])} / {r2(r['pixel_ap'])}" if r else "not run")
        body.append([rot] + cells)
    w.md("ablation_64k", "Which part matters? Rotation x INT4 quantizer at 64 KiB (Dev-27)",
         ["Rotation before INT4", "RTN (round-to-nearest)", "Clip (MSE-optimal scale)", "GPTQ (covariance-aware)"], body,
         ["Cell = AUPRO@5 / Pixel AP (%), equal-dataset macro; all banks store the PCA complement and cost the same bytes.",
          "Left DCT + GPTQ = Comp-LDCT-GPTQ4 (ours); left DCT + RTN = Comp-LDCT-RTN4; 2D DCT + RTN = Comp-DCT2D-RTN4; "
          "none + RTN = Comp-RTN4.",
          "Variants also in the CSV: diag(H)-weighted clip, Hessian off-diagonal x0.5, MSE-clip scales + GPTQ."])

    # Stage 6 rotation geometry table (already macro-aggregated in the source)
    rows6 = []
    for r in annotate(read_csv("mechanism/stage6_main_table_rotation.csv")):
        rows6.append({"method": r["method"], "budget": r["budget_n"], "kib": fnum(r["raw_kib_dev"]),
                      "peak_to_l2_max": fnum(r["peak_to_l2_max_dev"]), "rms_sin": fnum(r["rms_sin_dev"]),
                      "aupro5": fnum(r["dev_aupro05_pct"]), "pixel_ap": fnum(r["dev_pixel_ap_pct"]),
                      "image_auroc": fnum(r["dev_image_auroc_pct"]), "source": "Stage 6"})
    rows6.sort(key=lambda r: (budget_key(r["budget"]), -r["aupro5"]))
    cols6 = ["method", "budget", "kib", "peak_to_l2_max", "rms_sin", "aupro5", "pixel_ap", "image_auroc", "source"]
    w.csv("tables", "rotation_geometry", fmt_rows(rows6, cols6, 3), cols6)
    body = [[display(r["method"]), budget_label(r["budget"]), r2(r["kib"]), r2(r["peak_to_l2_max"], 3),
             r2(r["rms_sin"], 3), r2(r["aupro5"]), r2(r["pixel_ap"])] for r in rows6 if r["budget"] == "64k"]
    w.md("rotation_64k", "Rotations spread outliers before INT4 rounding (Stage 6, Dev-27, 64 KiB)",
         ["Method", "Budget", "KiB", "Peak/L2 (max)", "RMS sin(angle)", "AUPRO@5", "Pixel AP"], body,
         ["Peak/L2 = largest |entry| / column norm of the rotated basis (lower = fewer outliers).",
          "RMS sin(angle) = subspace error of the decoded bank vs the exact basis.",
          "Any orthogonal LEFT rotation (DCT or random Haar) gives the gain; a right-only DCT does not spread entries."])


def dataset_macro(rows: list[dict], keys: tuple[str, ...], metrics: dict[str, str]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k, "") for k in keys)].append(r)
    out = []
    for k, rs in groups.items():
        row = dict(zip(keys, k))
        row["n_classes"] = len(rs)
        for name, col in metrics.items():
            row[name] = mean([fnum(x.get(col)) for x in rs])
        out.append(row)
    return out


def write_holdouts(w: Writer) -> None:
    rows = []
    for rel in ("holdouts/stage4_mpdd.csv", "holdouts/stage4_loco.csv", "holdouts/stage4_ad2_public.csv",
                "holdouts/stage4_btad.csv"):
        src = read_csv(rel)
        for r in annotate(src, label_col="model", budget_col=None):
            r["subset"] = r.get("subset", "all") or "all"
            rows.append(r)
    agg = dataset_macro(rows, ("dataset", "subset", "method", "budget_n"),
                        {"kib": "raw_kib", "aupro5": "aupro_05_pct", "pixel_ap": "pixel_ap_pct", "image_auroc": "image_auroc_pct"})
    for r in agg:
        r["role"], r["budget"], r["source"] = role_of(r["method"]), r.pop("budget_n"), "Stage 4 (blind, full-frame)"
    agg.sort(key=lambda r: (r["dataset"], r["subset"], ROLE_ORDER.index(r["role"]), r["method"], budget_key(r["budget"])))
    cols = ["dataset", "subset", "role", "method", "budget", "kib", "aupro5", "pixel_ap", "image_auroc", "n_classes", "source"]
    w.csv("tables", "blind_holdouts", fmt_rows(agg, cols, 3), cols)
    idx = {(r["dataset"], r["subset"], r["method"], r["budget"]): r for r in agg}
    body = []
    for ds, sub in (("mpdd", "all"), ("mvtec_loco", "all"), ("mvtec_loco", "structural"), ("mvtec_loco", "logical"),
                    ("mvtec_ad2", "all"), ("btad", "all")):
        g = lambda m, b: idx.get((ds, sub, m, b))  # noqa: E731
        cells = []
        for m, b in (("PCA-FP16", "full"), ("Comp-INT8", "full"), ("PCA-INT8", "256k"), ("Comp-INT8", "256k"),
                     ("Comp-RTN4", "64k"), ("Comp-DCT2D-RTN4", "64k")):
            r = g(m, b)
            cells.append(r2(r["aupro5"]) if r else "")
        n = (g("Comp-INT8", "full") or {}).get("n_classes", "")
        name = DATASET_LABEL[ds] + (" public test" if ds == "mvtec_ad2" else "") + (f" / {sub}" if sub != "all" else "")
        body.append([f"{name} ({n} classes)"] + cells)
    w.md("blind_holdouts", "Blind holdouts (Stage 4, full-frame): AUPRO@5 (%)",
         ["Dataset", "PCA-FP16 full", "Comp-INT8 full", "PCA-INT8 @256 KiB", "Comp-INT8 @256 KiB",
          "Comp-RTN4 @64 KiB", "Comp-DCT2D-RTN4 @64 KiB"], body,
         ["Mean over the classes of each dataset; banks and protocol locked before the test sets were opened.",
          "These Stage 4 runs predate Comp-LDCT-GPTQ4; its holdout numbers are in external_64k.md (Stage 8).",
          "MVTec AD 2 = public test split. BTAD is a descriptive re-check (3 classes, no bootstrap).",
          "Bootstrap verdicts for every pair are in contrasts_holdouts.md."])


def write_external(w: Writer) -> None:
    rows = []
    for rel, keep in (
        ("external/stage8_external_frozen_table8.csv", lambda r: True),
        ("external/stage8c_external_patch.csv", lambda r: r["arm"] in ("rp_pca_tight_fp16", "top_fp16")),
        ("external/kolektorsdd2_results.csv", lambda r: True),
        ("external/stage8c_kolektor_rp_pca_tight.csv", lambda r: r["arm"] in ("rp_pca_tight_fp16",)),
    ):
        for r in annotate([r for r in read_csv(rel) if keep(r)]):
            r["subset"] = r.get("subset") or "all"
            r["file"] = rel
            rows.append(r)
    agg = dataset_macro(rows, ("dataset", "subset", "method", "scales", "budget_n"),
                        {"kib": "raw_kib", "aupro5": "aupro_05_pct", "small_aupro5": "small_aupro_05_pct",
                         "pixel_ap": "pixel_ap_pct", "image_auroc": "image_auroc_pct"})
    for r in agg:
        r["role"], r["budget"], r["source"] = role_of(r["method"]), r.pop("budget_n"), "Stage 8 / 8C (frozen Table 8 recipes)"
    agg.sort(key=lambda r: (r["dataset"], r["subset"], ROLE_ORDER.index(r["role"]), r["method"], budget_key(r["budget"])))
    cols = ["dataset", "subset", "role", "method", "scales", "budget", "kib", "aupro5", "small_aupro5", "pixel_ap",
            "image_auroc", "n_classes", "source"]
    w.csv("tables", "external_all", fmt_rows(agg, cols, 3), cols)
    idx = {(r["dataset"], r["subset"], r["method"], r["scales"], r["budget"]): r for r in agg}
    sets = [("mpdd", "all"), ("mvtec_loco", "all"), ("mvtec_loco", "structural"), ("mvtec_ad2", "test_public"),
            ("kolektorsdd2", "all")]
    methods = [("Comp-LDCT-GPTQ4", "392+784"), ("Comp-INT8", "392+784"), ("Comp-LDCT-GPTQ4", "784"),
               ("PCA-LDCT-GPTQ4", "392+784"), ("PCA-LDCT-Clip4", "392+784"), ("RP-PCA-Tight-FP16", "392+784"),
               ("RP-PCA-FP16", "392+784"), ("Coreset-PQ16-1NN", "392+784"), ("Coreset-INT8-1NN", "392+784")]
    body = []
    for m, sc in methods:
        cells = []
        for ds, sub in sets:
            r = idx.get((ds, sub, m, sc, "64k"))
            cells.append(r2(r["aupro5"]) if r else "")
        if any(cells):
            body.append([display(m) + ("" if sc == "392+784" else " (784 only)")] + cells)
    refs = []
    for ds, sub in sets:
        r = idx.get((ds, sub, "PCA-FP16", "392+784", "full"))
        refs.append(r2(r["aupro5"]) if r else "")
    body.append(["PCA-FP16 full rank (reference)"] + refs)
    w.md("external_64k", "External datasets at 64 KiB (frozen Dev-27 recipes): AUPRO@5 (%)",
         ["Method", "MPDD", "MVTec LOCO", "LOCO structural", "MVTec AD 2 (public)", "KolektorSDD2"], body,
         ["Mean over the classes of each dataset; no hyper-parameter was re-tuned on these sets.",
          "KolektorSDD2 was pre-registered (lock file written before inference).",
          "On MVTec AD 2 public the PCA-side banks lead on AUPRO@5 while Comp-LDCT-GPTQ4 leads on Pixel AP "
          "(see external_all.csv); docs/RESULTS.md explains this 'detector shift'.",
          "Empty cell = not run for that dataset."])


def write_ad2_private(w: Writer) -> None:
    rows = []
    for rel in ("ad2_private/stage4_ad2_private_leaderboard_bplus_256k.json",
                "ad2_private/stage8_ad2_private_leaderboard_s2_64k.json"):
        d = read_json(rel)
        p = parse_legacy(d["arm"])
        for split, vals in d["overall_macro"].items():
            rows.append({"method": p.label, "budget": p.budget, "bank_kib": fnum(d["bank_kib_mean_ad2"]),
                         "split": split, "aupro5": vals["aupro_05_pct"], "seg_f1": vals["seg_f1_pct"],
                         "class_f1_not_used": vals["class_f1_pct"], "submission_date": d["submission_date"],
                         "source": "MVTec benchmark server (official)"})
    cols = ["method", "budget", "bank_kib", "split", "aupro5", "seg_f1", "class_f1_not_used", "submission_date", "source"]
    w.csv("tables", "ad2_private_server", fmt_rows(rows, cols, 2), cols)
    body = [[display(r["method"]), r2(r["bank_kib"]), r["split"], r2(r["aupro5"]), r2(r["seg_f1"]), r["submission_date"]]
            for r in rows]
    w.md("ad2_private_server", "MVTec AD 2 hidden test sets (official evaluation server)",
         ["Method", "Bank KiB", "Split", "AU-PRO@0.05", "SegF1", "Submitted"], body,
         ["Scores returned by the official MVTec AD 2 server on the private (hidden) splits.",
          "Comp-LDCT-GPTQ4 uses 3.89x fewer bytes than Comp-INT8 and loses ~1.5 pp AU-PRO.",
          "ClassF1 is intentionally not reported: a public-split audit showed the pixel threshold flags almost every "
          "normal image, so ClassF1 sits at the 'flag everything' level for both banks (see docs/RESULTS.md)."])


def write_efficiency(w: Writer) -> None:
    # Multi-SKU footprint: column names carry legacy labels
    rows = read_csv("efficiency/stage8_multi_sku_footprint.csv")
    rename = {}
    for c in rows[0]:
        if c.endswith("_total_mib"):
            p = parse_legacy(c[: -len("_total_mib")])
            rename[c] = f"{p.label} @ {budget_label(p.budget)}"
    out = []
    for r in rows:
        rr = {"n_skus": r["n_skus"], "shared_backbone_mib": r2(fnum(r["shared_backbone_mib"]))}
        rr.update({rename[c]: r2(fnum(r[c])) for c in rename})
        out.append(rr)
    w.csv("tables", "multi_sku_footprint", out, ["n_skus", "shared_backbone_mib"] + list(rename.values()))
    w.md("multi_sku_footprint", "Total memory for many product types (SKUs), MiB",
         ["SKUs", "DINOv2 backbone (shared)"] + [display(v.split(" @ ")[0]) + " @ " + v.split(" @ ")[1] for v in rename.values()],
         [[r["n_skus"], r["shared_backbone_mib"]] + [r[v] for v in rename.values()] for r in out],
         ["Backbone weights are shared; every SKU adds one bank. Totals include the backbone."])

    # GPU / CPU load and scoring latency (Stage 8 profile, per-class median)
    prof = annotate(read_csv("efficiency/stage8_multiclass_gpu_cpu_profile.csv"), budget_col=None)
    agg = dataset_macro(prof, ("device", "method", "budget_n"),
                        {"kib": "raw_kib", "load_p50_ms": "load_p50_ms", "qr_p50_ms": "qr_p50_ms",
                         "score_p50_ms": "score_p50_ms", "q_vram_kib": "q_vram_kib"})
    for r in agg:
        r["budget"] = r.pop("budget_n")
    agg.sort(key=lambda r: (r["device"], r["method"], budget_key(r["budget"])))
    cols = ["device", "method", "budget", "kib", "load_p50_ms", "qr_p50_ms", "score_p50_ms", "q_vram_kib", "n_classes"]
    w.csv("tables", "latency_profile", fmt_rows(agg, cols, 3), cols)
    body = [[r["device"].replace("gpu_l4", "GPU (NVIDIA L4)").replace("cpu", "CPU"), display(r["method"]),
             budget_label(r["budget"]), r2(r["kib"]), r2(r["load_p50_ms"]), r2(r["qr_p50_ms"]), r2(r["score_p50_ms"])]
            for r in agg]
    w.md("latency_profile", "Switching product types: bank load and scoring time (median, ms)",
         ["Device", "Method", "Budget", "KiB", "Load (incl. QR)", "QR only", "Score (precomputed features)"], body,
         ["Stage 8 profile over 6 Dev-27 classes (mvtec_ad: bottle, cable, screw; visa: candle, macaroni2, pcb3); "
          "scoring excludes the shared DINOv2 forward pass.",
          "Stage 3 end-to-end L4 latency (44-58 ms/image incl. backbone, ~234 MiB peak VRAM) is in latency_l4_stage3.csv."])

    l4 = annotate(read_csv("efficiency/stage3_l4_profile.csv"), label_col="model", budget_col=None)
    agg = dataset_macro(l4, ("method", "budget_n"),
                        {"kib": "raw_kib", "load_total_ms": "load_total_ms", "load_qr_ms": "load_qr_ms",
                         "e2e_p50_ms": "e2e_p50_ms", "e2e_p95_ms": "e2e_p95_ms", "peak_vram_mib": "peak_vram_mib"})
    for r in agg:
        r["budget"] = r.pop("budget_n")
    agg.sort(key=lambda r: (r["method"], budget_key(r["budget"])))
    cols = ["method", "budget", "kib", "load_total_ms", "load_qr_ms", "e2e_p50_ms", "e2e_p95_ms", "peak_vram_mib", "n_classes"]
    w.csv("tables", "latency_l4_stage3", fmt_rows(agg, cols, 3), cols)

    ent = annotate(read_csv("efficiency/stage8_entropy_coding_dev27.csv"), budget_col=None)
    groups = defaultdict(list)
    for r in ent:
        groups[(r["method"], r["budget_n"])].append(r)
    rows = []
    for (m, b), rs in groups.items():
        rows.append({"method": m, "budget": b, "raw_kib": eq_macro(rs, "raw_bytes") / 1024,
                     "zlib_kib": eq_macro(rs, "zlib_bytes") / 1024, "zstd_kib": eq_macro(rs, "zstd_bytes") / 1024})
    rows.sort(key=lambda r: (r["method"], budget_key(r["budget"])))
    cols = ["method", "budget", "raw_kib", "zlib_kib", "zstd_kib"]
    w.csv("tables", "lossless_coding", fmt_rows(rows, cols, 2), cols)


def write_cross_backbone(w: Writer) -> None:
    rows = []
    for rel in ("robustness/stage8b_wrn50_dev27.csv", "robustness/stage8b_clip_b16_dev27.csv"):
        rows += annotate(read_csv(rel))
    for r in annotate(read_csv("robustness/stage8_s2_dinov2_s14_dev27.csv")):
        rows.append(r)
    for r in annotate(read_csv("robustness/stage8b_dino_blocks_dev27.csv")):
        rows.append(r)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["backbone_n"], r["blocks"], r["method"], r["budget_n"])].append(r)
    out = []
    for (bb, bl, m, b), rs in groups.items():
        out.append({"backbone": bb, "blocks": bl if bb.startswith("DINOv2-B") else "", "role": role_of(m), "method": m,
                    "budget": b, "kib": eq_macro(rs, "raw_kib"), "aupro5": eq_macro(rs, "aupro_05_pct"),
                    "pixel_ap": eq_macro(rs, "pixel_ap_pct"), "n_classes": len(rs)})
    out.sort(key=lambda r: (r["backbone"], r["blocks"], ROLE_ORDER.index(r["role"]), r["method"], budget_key(r["budget"])))
    cols = ["backbone", "blocks", "role", "method", "budget", "kib", "aupro5", "pixel_ap", "n_classes"]
    w.csv("tables", "cross_backbone", fmt_rows(out, cols, 3), cols)
    idx = {(r["backbone"], r["blocks"], r["method"], r["budget"]): r for r in out}
    body = []
    for bb, bl in (("DINOv2-B/14-reg4", "1-4"), ("DINOv2-B/14-reg4", "5-8"), ("DINOv2-B/14-reg4", "8-11"),
                   ("DINOv2-S/14-reg4", ""), ("WideResNet-50", ""), ("CLIP ViT-B/16", "")):
        g = lambda m, b: idx.get((bb, bl, m, b))  # noqa: E731
        cells = []
        for m, b in (("PCA-FP16", "full"), ("Comp-LDCT-GPTQ4", "64k"), ("Comp-LDCT-RTN4", "64k"),
                     ("PCA-LDCT-Clip4", "64k"), ("Comp-LDCT-GPTQ4", "32k")):
            r = g(m, b)
            cells.append(r2(r["aupro5"]) if r else "")
        body.append([bb + (f", blocks {bl}" if bl else "")] + cells)
    w.md("cross_backbone", "Other backbones and DINOv2 depths (Dev-27): AUPRO@5 (%)",
         ["Backbone", "PCA-FP16 full", "Comp-LDCT-GPTQ4 ★ @64 KiB", "Comp-LDCT-RTN4 @64 KiB",
          "PCA-LDCT-Clip4 @64 KiB", "Comp-LDCT-GPTQ4 ★ @32 KiB"], body,
         ["The paper's setting is DINOv2-B/14-reg4, blocks 5-8, two scales.",
          "The DINOv2-B/14-reg4, blocks 5-8 row comes from the Stage 8B block-depth run (83.28 / 82.59 at 64 KiB), "
          "which differs by 0.01 / 0.08 pp from Stage 8 Table 8 (83.27 / 82.67 in dev27_64k.md) due to separate L4 run variance.",
          "On WRN50 and CLIP the PCA side wins at 64 KiB: the complement trick is specific to backbones whose "
          "normal patches fill most of the feature space (DINOv2).",
          "DINOv2-S/14 rows come from the Stage 8 S/14 run (64 KiB not run there; 32 KiB shown). The Stage 3 S/14 run "
          "at 64 KiB (Comp-INT8, Comp-DCT2D-RTN4, PCA-INT8) is in dinov2_s14_stage3.csv; bootstrap contrasts for "
          "these backbones and DINOv2 depths are in cross_backbone_contrasts.csv.",
          "Empty cell = not run."])


def write_per_class(w: Writer) -> None:
    """Long per-class files with the new names (one per source group, deduplicated by canonical key)."""
    cols = ["dataset", "subset", "category", "method", "budget", "scales", "backbone", "blocks", "variant", "group",
            "kib", "aupro5", "small_aupro5", "pixel_ap", "image_auroc", "legacy_label", "source_file"]
    plan = {
        "dev27_per_class": [("dev27/stage8_table8_dev27.csv", "arm", "budget"),
                            ("dev27/stage8c_dev27_rp_pca_tight.csv", "arm", "budget")],
        "holdouts_per_class": [(f"holdouts/stage4_{d}.csv", "model", None) for d in ("mpdd", "loco", "ad2_public", "btad")],
        "external_per_class": [("external/stage8_external_frozen_table8.csv", "arm", "budget"),
                               ("external/stage8c_external_patch.csv", "arm", "budget"),
                               ("external/kolektorsdd2_results.csv", "arm", "budget"),
                               ("external/stage8c_kolektor_rp_pca_tight.csv", "arm", "budget")],
        "stage9_per_class": [("stage9/stage9_0_ceiling_dev27.csv", "arm", "budget"),
                             ("stage9/stage9b_pilot_ablation.csv", "arm", "budget"),
                             ("stage9/stage9c_cross_family_dev27.csv", "arm", "budget")],
    }
    for name, srcs in plan.items():
        out = []
        seen: set[tuple[str, ...]] = set()
        for rel, lab, bcol in srcs:
            for r in annotate(read_csv(rel), label_col=lab, budget_col=bcol):
                subset = r.get("subset", "")
                norm_subset = subset or "all"
                key = (r["dataset"], norm_subset, r["category"], r["method"], r["budget_n"],
                       r["scales"], r["backbone_n"], r["blocks"], r["variant"])
                if key in seen:
                    continue
                seen.add(key)
                out.append({"dataset": r["dataset"], "subset": subset, "category": r["category"],
                            "method": r["method"], "budget": r["budget_n"], "scales": r["scales"],
                            "backbone": r["backbone_n"], "blocks": r["blocks"], "variant": r["variant"],
                            "group": r.get("group", ""), "kib": r.get("raw_kib", ""),
                            "aupro5": r.get("aupro_05_pct", ""), "small_aupro5": r.get("small_aupro_05_pct", ""),
                            "pixel_ap": r.get("pixel_ap_pct", ""), "image_auroc": r.get("image_auroc_pct", ""),
                            "legacy_label": r[lab], "source_file": rel})
        w.csv("per_class", name, out, cols)


def write_index(w: Writer) -> None:
    lines = ["# Presentation tables", "",
             "Generated by `python scripts/build_results.py` from `data/`; do not edit by hand.",
             "Method names: see [NAMING.md](../../NAMING.md). ★ = proposed method.", ""]
    for name, title in w.index:
        lines.append(f"- [{title}]({name}.md) (CSV: `{name}.csv` where available)")
    lines += ["", "Machine-readable extras: `dev27_all_methods.csv`, `statistical_contrasts.csv`, "
              "`ablation_rotation_quantizer.csv`, `rotation_geometry.csv`, `external_all.csv`, `latency_l4_stage3.csv`, "
              "`lossless_coding.csv`, `benchmark_100pct_contrasts.csv`, `benchmark_100pct_sensitivity.csv`, "
              "`benchmark_100pct_cross_backbone.csv`, `sota_lowmem_contrasts.csv`, "
              "`sota_lowmem_realiad_extra_contrasts.csv`, "
              "`subspacead_g_contrasts.csv`, `bits_rotations_dev27_contrasts.csv`, "
              "`realiad_gptq4_vs_rtn4_contrasts.csv`, `offline_build_t4.csv`, "
              "`gptq_optimality_dev27_lown.csv`, `gptq_optimality_dev27_contrasts.csv`, "
              "`multisku_1000_scaling.csv`, `offline_encode_cpu.csv`, "
              "`realiad_followup_contrasts.csv`, `realiad_followup_breakeven.csv`, "
              "`dinov2s_16k_dev27_contrasts.csv`, `systems_unified_table8_multisku.csv`, "
              "`systems_unified_table8_encode.csv`, `local_subspace_lasq_dev27.csv`, "
              "`local_subspace_lasq_contrasts.csv`; per-class rows in `../per_class/`.", ""]
    (w.out / "tables" / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


# ============================================================================ main


def build(out: Path, *, figures: bool = True) -> None:
    w = Writer(out)
    contrasts = build_contrasts()
    dev = dev27_rows()
    write_dev27(w, dev, contrasts)
    write_contrasts(w, contrasts)
    write_hypotheses(w, contrasts)
    write_stage7(w, contrasts)
    write_ablation(w)
    write_holdouts(w)
    write_external(w)
    write_ad2_private(w)
    write_efficiency(w)
    write_cross_backbone(w)
    write_per_class(w)
    from scripts import tables_extra  # noqa: PLC0415

    facts = tables_extra.write_all(w, sys.modules[__name__], dev)
    write_index(w)
    if figures:
        from scripts import figures as figs  # noqa: PLC0415

        figs.make_all(out, dev, facts)


def compare_dirs(a: Path, b: Path) -> list[str]:
    """Tables must match byte for byte; figures (PNG/SVG) depend on fonts and OS, so only their presence is checked."""
    diffs = []
    for p in sorted(a.rglob("*")):
        if p.is_file():
            q = b / p.relative_to(a)
            if not q.exists():
                diffs.append(f"missing in results/: {p.relative_to(a)}")
            elif p.suffix not in (".png", ".svg") and not filecmp.cmp(p, q, shallow=False):
                diffs.append(f"differs: {p.relative_to(a)}")
    for q in sorted(b.rglob("*")):
        if q.is_file() and not (a / q.relative_to(b)).exists():
            diffs.append(f"stale file in results/: {q.relative_to(b)}")
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify results/ is up to date instead of writing it")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    target = REPO / "results"
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp), figures=not args.no_figures)
            diffs = compare_dirs(Path(tmp), target)
        if diffs:
            print("results/ is out of date:\n  " + "\n  ".join(diffs))
            return 1
        print("results/ is up to date")
        return 0
    if target.exists():
        shutil.rmtree(target)
    build(target, figures=not args.no_figures)
    print(f"wrote {sum(1 for p in target.rglob('*') if p.is_file())} files to results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
