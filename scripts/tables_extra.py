"""Round-2 tables: ablations, mechanism evidence, robustness, Stage 9 (quantization ceiling).

Called from scripts/build_results.py as ``write_all(writer, helpers, dev_rows)``, where ``helpers`` is the
build_results module (read_csv, annotate, eq_macro, ...). Every table is generated from data/ and uses only
the technique-chain names; see results/tables/ablations.md for the question each table answers.
"""

from __future__ import annotations

from collections import defaultdict
import math
import re

# Files read only as provenance evidence (locks, submission manifests, run summaries whose numbers are
# recomputed from the per-class CSVs). tests/test_data_usage.py checks every other data file is used.
PROVENANCE_ONLY = {
    "protocol/protocol_v3.json", "protocol/stage4_lock_manifest.json", "protocol/stage7_lock_v2_manifest.json",
    "protocol/stage7_lock_v2_manifest.json.sha256", "protocol/stage8_blind_lock_manifest.json",
    "protocol/ad2_private_s2_submission_manifest.json", "protocol/stage4_ad2_submissions_sha256.json",
    "external/kolektor_pre_inference_lock.json", "external/kolektor_post_inference_lock.json",
    "dev27/stage1_bootstrap_verdicts.json", "dev27/stage8c_dev27_summary.json", "external/stage8c_external_summary.json",
    "robustness/stage8b_dino_blocks_summary.json", "mechanism/stage6_m1_rotation_per_cat.csv",
    "mechanism/stage6_parity_check.json",  # Stage 6 re-run reproduced Stage 1 banks: 54/54 pairs, 0 byte mismatches
}

GATES = {
    "delta_64k_vs_c0_ge_030": "64 KiB: AUPRO@5 gain over Comp-DCT2D-RTN4 >= +0.30 pp",
    "bonf975_low_64k_vs_c0_gt_0": "64 KiB: Bonferroni 97.5 % CI of that gain above 0",
    "mvtec_64k_vs_c0_ge_neg020": "64 KiB: MVTec AD part not worse by more than 0.20 pp",
    "visa_64k_vs_c0_ge_neg020": "64 KiB: VisA part not worse by more than 0.20 pp",
    "delta_128k_vs_c0_ge_neg010": "128 KiB: not worse by more than 0.10 pp",
    "full_vs_c0_ci95_low_ge_neg010": "full rank: CI lower bound vs Comp-DCT2D-RTN4 >= -0.10 pp",
    "full_vs_fp16_obs_ge_neg050": "full rank: within 0.50 pp of PCA-FP16",
    "sp5_q25_drop_64k_le_030": "64 KiB: Small-AUPRO@5 drop <= 0.30 pp",
    "pixel_ap_drop_64k_le_030": "64 KiB: Pixel AP drop <= 0.30 pp",
    "min_sigma_min_W_ge_050": "decoded basis well conditioned (sigma_min >= 0.50)",
    "no_rank_deficiency": "no rank-deficient bank", "all_finite": "all scores finite",
    "zero_byte_overhead_all": "0 extra bytes vs Comp-DCT2D-RTN4", "all_under_cap": "every bank under its byte cap",
}

MICRO = {
    "gaussian_k3_s4_04_06": "Gaussian blur k=3 sigma=4, fusion 0.4/0.6 (default)",
    "gaussian_k25_s4_04_06": "true Gaussian blur k=25 sigma=4, fusion 0.4/0.6",
    "box3_04_06": "box blur 3x3, fusion 0.4/0.6",
    "none_04_06": "no blur, fusion 0.4/0.6",
    "gaussian_k3_s4_05_05": "Gaussian blur k=3 sigma=4, fusion 0.5/0.5",
    "mtop_0.005": "image score = mean of top 0.5 % pixels (default 1 %)",
    "mtop_0.02": "image score = mean of top 2 % pixels (default 1 %)",
}


def _agg(h, rows, keys, metrics):
    """Equal-dataset macro (Dev-27) per group."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for k, rs in groups.items():
        row = dict(zip(keys, k))
        row["n_classes"] = len(rs)
        for name, col in metrics.items():
            row[name] = h.eq_macro(rs, col)
        out.append(row)
    return out


DEV_METRICS = {"kib": "raw_kib", "aupro5": "aupro_05_pct", "small_aupro5": "small_aupro_05_pct",
               "pixel_ap": "pixel_ap_pct", "image_auroc": "image_auroc_pct"}


# ============================================================================ head-free pipeline, blocks


def head_free(w, h) -> dict:
    rows = h.annotate(h.read_csv("ablation/stage2_v3_ablation_M0_M5.csv"), label_col="variant", budget_col=None)
    agg = _agg(h, rows, ("method", "blocks", "variant"),
               {"kib": "raw_kib", "head_kib": "head_kib", "aupro5": "aupro_05_pct", "pixel_ap": "pixel_ap_pct"})
    agg.sort(key=lambda r: (r["blocks"], r["kib"]))
    cols = ["method", "blocks", "variant", "kib", "head_kib", "aupro5", "pixel_ap", "n_classes"]
    w.csv("tables", "head_free_pipeline", h.fmt_rows(agg, cols, 3), cols)
    body = [[r["variant"] or "head-free (as used)", r["blocks"], h.r2(r["kib"]), h.r2(r["head_kib"]),
             h.r2(r["aupro5"]), h.r2(r["pixel_ap"])] for r in agg]
    w.md("head_free_pipeline", "Do extra heads help? (Stage 2, Dev-27, Comp-DCT2D-RTN4 at full rank)",
         ["Pipeline variant", "DINOv2 blocks", "KiB (bank + head)", "Head KiB", "AUPRO@5", "Pixel AP"], body,
         ["All rows use the first INT4 codec (Comp-DCT2D-RTN4) at full rank; only the post-processing heads change.",
          "A K-means context head adds ~0.6 pp AUPRO but almost doubles the bytes; spatial calibration and global "
          "heads change AUPRO by 0.1 pp or less. The head-free pipeline was kept so the comparison isolates the codec.",
          "Blocks 5-9 score higher on Dev-27 than blocks 5-8; blocks 5-8 were fixed by the protocol before this "
          "ablation (see blocks_5_8_vs_5_9.md) and kept for all later stages."])
    m = {(r["blocks"], r["variant"]): r for r in agg}

    # matched blocks 5..9 control vs the Stage 1 (blocks 5..8) numbers
    b59 = _agg(h, h.annotate(h.read_csv("ablation/stage2_dev_blocks5to9_matched.csv"), label_col="tag", budget_col=None),
               ("method", "budget_n"), {"kib": "raw_kib", "aupro5": "aupro_05_pct", "pixel_ap": "pixel_ap_pct",
                                        "image_auroc": "image_auroc_pct"})
    s1 = []
    for rel in ("dev27/stage1_h1_h2.csv", "dev27/stage1_h4_codecs.csv"):
        s1 += [r for r in h.annotate(h.read_csv(rel), label_col="tag", budget_col=None)
               if r["variant"] == "" and r["side_mode"] in ("adaptive", "top")]
    b58 = {(r["method"], r["budget_n"]): r for r in _agg(h, s1, ("method", "budget_n"), {"aupro5": "aupro_05_pct",
                                                                                           "kib": "raw_kib"})}
    rows = []
    for r in sorted(b59, key=lambda r: (r["method"], h.budget_key(r["budget_n"]))):
        ref = b58.get((r["method"], r["budget_n"]), {})
        rows.append({"method": r["method"], "budget": r["budget_n"], "kib_5_9": r["kib"], "aupro5_5_9": r["aupro5"],
                     "kib_5_8": ref.get("kib", math.nan), "aupro5_5_8": ref.get("aupro5", math.nan)})
    cols = ["method", "budget", "kib_5_8", "aupro5_5_8", "kib_5_9", "aupro5_5_9"]
    w.csv("tables", "blocks_5_8_vs_5_9", h.fmt_rows(rows, cols, 3), cols)
    w.md("blocks_5_8_vs_5_9", "DINOv2 blocks 5-8 (used) vs 5-9 (matched control, Stage 2, Dev-27)",
         ["Method", "Budget", "KiB, blocks 5-8", "AUPRO@5, blocks 5-8", "KiB, blocks 5-9", "AUPRO@5, blocks 5-9"],
         [[h.display(r["method"]), h.budget_label(r["budget"]), h.r2(r["kib_5_8"]), h.r2(r["aupro5_5_8"]),
           h.r2(r["kib_5_9"]), h.r2(r["aupro5_5_9"])] for r in rows],
         ["Blocks 5-9 lift every codec by 0.7-1.4 pp on Dev-27 but need slightly more complement columns; the ranking "
          "of the codecs is unchanged, which is what the paper's claims rest on.",
          "Blocks 5-8 were frozen before the blind holdouts; switching now would make those results post hoc."])
    return {"core": m[("5-8", "")], "ctx": m[("5-8", "+ spatial calibration (alpha 0) + K-means context head")],
            "b59": m[("5-9", "")]}


# ============================================================================ hyper-parameters


def hyperparameters(w, h, dev_idx) -> list[dict]:
    out = []

    def add(param, setting, default, rows):
        for r in rows:
            out.append({"parameter": param, "setting": setting, "default": default, "method": r["method"],
                        "budget": r["budget_n"],
                        **{k: r[k] for k in ("kib", "aupro5", "small_aupro5", "pixel_ap", "image_auroc")}})

    for rel, param in (("ablation/stage8_gamma_sweep_dev27.csv", "GPTQ damping gamma"),
                       ("ablation/stage8_actorder_dev27.csv", "GPTQ row order")):
        for r in _agg(h, h.annotate(h.read_csv(rel)), ("method", "variant", "budget_n"), DEV_METRICS):
            setting = r["variant"].split("=", 1)[1]
            add(param, setting, setting in ("0.01", "desc"), [r])
    tau = h.annotate(h.read_csv("ablation/stage8_tau_sweep_dev27.csv"))
    for r in _agg(h, tau, ("method", "budget_n", "tau"), {**DEV_METRICS, "comp_frac": "minor_chosen_frac"}):
        # At low tau the PCA subspace is smaller than the complement and the adaptive rule stores the PCA side.
        if r["comp_frac"] < 1.0 and r["method"].startswith("Comp-"):
            r["method"] = "Adapt-" + r["method"][len("Comp-"):]
        setting = r["tau"] + ("" if r["comp_frac"] >= 1.0 else f" (complement stored for {r['comp_frac'] * 100:.0f} % of class-scales)")
        add("variance threshold tau", setting, r["tau"] == "0.99", [r])
    for r in _agg(h, h.annotate(h.read_csv("ablation/stage8_micro_controls_dev27.csv")), ("method", "variant", "budget_n"),
                  DEV_METRICS):
        key = r["variant"].split("=", 1)[1]
        add("post-processing", MICRO[key], key == "gaussian_k3_s4_04_06", [r])
    for r in _agg(h, h.annotate(h.read_csv("ablation/stage8_res392_518_dev27.csv")), ("method", "budget_n"), DEV_METRICS):
        add("input scales", "392 + 518 px", False, [r])
        ref = dev_idx.get((r["method"], "392+784", r["budget_n"]))
        if ref:
            out.append({"parameter": "input scales", "setting": "392 + 784 px", "default": True, "method": r["method"],
                        "budget": r["budget_n"],
                        **{k: ref[k] for k in ("kib", "aupro5", "small_aupro5", "pixel_ap", "image_auroc")}})
    cols = ["parameter", "setting", "default", "method", "budget", "kib", "aupro5", "small_aupro5", "pixel_ap",
            "image_auroc"]
    w.csv("tables", "hyperparameter_sensitivity", h.fmt_rows(out, cols, 3), cols)
    focus = [r for r in out if r["method"] in ("Comp-LDCT-GPTQ4", "Adapt-LDCT-GPTQ4") and r["budget"] == "64k"]
    body = [[r["parameter"], r["setting"] + (" (default)" if r["default"] and "default" not in r["setting"] else ""),
             h.display(r["method"]), h.r2(r["kib"]), h.r2(r["aupro5"]), h.r2(r["small_aupro5"]), h.r2(r["pixel_ap"]),
             h.r2(r["image_auroc"])]
            for r in focus]
    w.md("hyperparameter_sensitivity", "Are the numbers tuned? Sensitivity of the 64 KiB INT4 bank (Dev-27)",
         ["Parameter", "Setting", "Bank", "KiB", "AUPRO@5", "Small-AUPRO@5", "Pixel AP", "I-AUROC"], body,
         ["Each block changes one setting and keeps the others at their defaults; values are equal-dataset macros (%).",
          "tau <= 0.95: the PCA subspace that explains tau of the variance becomes smaller than its complement, so the "
          "adaptive rule stores the PCA side (named Adapt-LDCT-GPTQ4) and accuracy drops to the PCA-side level. At "
          "0.98 the complement is stored for 96 % of class-scales; from 0.99 for all, and the result is stable.",
          "All defaults were fixed before Stage 8. Other methods and the full-rank budget are in hyperparameter_sensitivity.csv.",
          "The 392 + 784 px row is the Stage 8 Table 8 run; the other rows come from separate Stage 8 runs of the same bank."])
    return out


# ============================================================================ column allocation & truncation side


def allocation(w, h) -> None:
    supp = h.read_csv("ablation/stage6_supp_table_allocation.csv")
    per_cat = h.read_csv("ablation/stage6_m3_allocation_per_cat.csv")
    fam = {"bplus_int8": "Comp-INT8", "v3_dct4": "Comp-DCT2D-RTN4"}
    cols_check = defaultdict(list)
    for r in per_cat:
        cols_check[(r["budget"], r["family"], r["allocation"], r["minor_strategy"])].append(h.fnum(r["cols_392"]))
    rows = []
    for r in supp:
        key = (r["budget"], r["family"], r["allocation"], r["minor_strategy"])
        rows.append({"method": fam[r["family"]], "budget": r["budget"], "allocation": r["allocation"],
                     "column_choice": r["minor_strategy"], "mean_cols_392": h.fnum(r["mean_cols_392"]),
                     "mean_cols_392_from_per_class": h.mean(cols_check[key]), "mean_cols_784": h.fnum(r["mean_cols_784"]),
                     "kib": h.fnum(r["raw_kib_dev"]), "aupro5": h.fnum(r["dev_aupro05_pct"]),
                     "pixel_ap": h.fnum(r["dev_pixel_ap_pct"]), "source": "Stage 6 M3"})
    s1 = []
    for rel in ("dev27/stage1_h1_h2.csv", "dev27/stage1_h4_codecs.csv"):
        s1 += h.annotate(h.read_csv(rel), label_col="tag", budget_col=None)
    for r in _agg(h, [r for r in s1 if r["side_mode"] in ("adaptive", "minor")],
                  ("method", "budget_n", "variant", "side_mode"), DEV_METRICS):
        rows.append({"method": r["method"], "budget": r["budget_n"],
                     "allocation": "rank_proportional" if "rank-proportional" in r["variant"] else "equal_50_50",
                     "column_choice": ("strided" if "strided" in r["variant"] else "contiguous")
                     + (" (side forced to Comp)" if r["side_mode"] == "minor" else ""),
                     "kib": r["kib"], "aupro5": r["aupro5"], "pixel_ap": r["pixel_ap"], "source": "Stage 1"})
    rows.sort(key=lambda r: (r["source"], r["method"], h.budget_key(r["budget"]), r["allocation"], r["column_choice"]))
    cols = ["source", "method", "budget", "allocation", "column_choice", "mean_cols_392", "mean_cols_392_from_per_class",
            "mean_cols_784", "kib", "aupro5", "pixel_ap"]
    w.csv("tables", "column_allocation", h.fmt_rows(rows, cols, 3), cols)
    label = {"equal_50_50": "equal bytes per scale (default)", "fusion_40_60": "bytes in the 0.4/0.6 fusion ratio",
             "rank_proportional": "bytes proportional to each scale's rank", "spectral_optimal": "spectral-optimal split"}
    body = [[h.display(r["method"]), h.budget_label(r["budget"]), label[r["allocation"]], r["column_choice"],
             h.r2(r["mean_cols_392"], 1), h.r2(r["mean_cols_784"], 1), h.r2(r["aupro5"]), h.r2(r["pixel_ap"])]
            for r in rows if r["source"] == "Stage 6 M3"]
    w.md("column_allocation", "How to split the budget between the two scales, and which complement columns to keep (Stage 6)",
         ["Method", "Budget", "Byte split", "Columns kept", "Mean cols 392", "Mean cols 784", "AUPRO@5", "Pixel AP"], body,
         ["contiguous = the lowest-variance tail of the spectrum (default); strided = evenly spaced complement directions.",
          "At 64 KiB strided columns or a spectral-optimal split raise AUPRO@5 by up to ~0.6-0.75 pp but lower Pixel AP "
          "by ~1-1.5 pp; the pre-registered (exploratory) bootstrap is INCONC at 64 KiB and EQUIV at 128 KiB "
          "(contrasts_dev27.md), so the simplest rule (equal split, contiguous tail) was kept.",
          "Stage 1 rows (rank-proportional split, strided, side forced to Comp) are in column_allocation.csv."])


def truncation_side(w, h) -> None:
    rows = h.annotate(h.read_csv("mechanism/stage6_m2_truncation_fp32_per_cat.csv"), label_col="tag", budget_col=None)
    agg = _agg(h, rows, ("method", "budget_n"), {"aupro5": "aupro_05_pct", "pixel_ap": "pixel_ap_pct",
                                                  "image_auroc": "image_auroc_pct"})
    idx = {(r["method"], r["budget_n"]): r for r in agg}
    full = idx[("PCA-FP32", "full")]
    out = []
    for b in ("256k", "128k", "64k"):
        c, p = idx[("Comp-FP32", b)], idx[("PCA-FP32", b)]
        out.append({"budget": b, "comp_aupro5": c["aupro5"], "pca_aupro5": p["aupro5"], "comp_pixel_ap": c["pixel_ap"],
                    "pca_pixel_ap": p["pixel_ap"], "full_aupro5": full["aupro5"], "full_pixel_ap": full["pixel_ap"]})
    cols = list(out[0])
    w.csv("tables", "truncation_side", h.fmt_rows(out, cols, 3), cols)
    w.md("truncation_side", "Without any quantization: which side should be cut to fit the budget? (Stage 6, FP32, Dev-27)",
         ["Columns of", "Keep Comp tail: AUPRO@5", "Keep PCA head: AUPRO@5", "Keep Comp tail: Pixel AP",
          "Keep PCA head: Pixel AP"],
         [[h.budget_label(r["budget"]) + " INT8 bank", h.r2(r["comp_aupro5"]), h.r2(r["pca_aupro5"]), h.r2(r["comp_pixel_ap"]),
           h.r2(r["pca_pixel_ap"])] for r in out],
         [f"FP32 banks with the same number of columns as the INT8 bank at that budget; full detector = "
          f"{h.r2(full['aupro5'])} AUPRO@5 / {h.r2(full['pixel_ap'])} Pixel AP.",
          "Dropping PCA directions removes normal variation the residual needs; dropping the high-variance end of the "
          "complement keeps the directions in which small defects stand out. The gain comes from the side choice, "
          "not from quantization."])

    m1 = h.read_csv("mechanism/stage6_m1_top_vs_minor_int4_full.csv")
    rows = []
    for r in m1:
        p = h.parse_legacy(r["arm"], side=r["side"])
        rows.append(dict(r, method=p.label))
    agg = _agg(h, rows, ("method",), {"kib": "raw_kib", "rms_sin": "rms_sin_mean", "aupro5": "aupro_05_pct",
                                      "pixel_ap": "pixel_ap_pct"})
    agg.sort(key=lambda r: (r["method"].split("-")[0], r["kib"]))
    cols = ["method", "kib", "rms_sin", "aupro5", "pixel_ap", "n_classes"]
    w.csv("tables", "int4_side_full_rank", h.fmt_rows(agg, cols, 3), cols)
    w.md("int4_side_full_rank", "INT4 at full rank on each side (Stage 6, Dev-27)",
         ["Method", "KiB", "RMS sin(angle)", "AUPRO@5", "Pixel AP"],
         [[h.display(r["method"]), h.r2(r["kib"]), h.r2(r["rms_sin"], 3), h.r2(r["aupro5"]), h.r2(r["pixel_ap"])]
          for r in agg],
         ["At full rank the PCA side needs ~3x more columns than the complement for the same detector; "
          "the rotation helps INT4 on both sides."])

    leak = h.annotate(h.read_csv("mechanism/stage6_m2_leakage_per_cat.csv"))
    agg = _agg(h, leak, ("method", "budget_n"), {"rms_sin": "rms_sin", "pred_delta": "build_pred_delta",
                                                 "test_normal_delta": "test_normal_mean_delta"})
    agg.sort(key=lambda r: (h.budget_key(r["budget_n"]), r["rms_sin"]))
    cols = ["method", "budget_n", "rms_sin", "pred_delta", "test_normal_delta", "n_classes"]
    w.csv("tables", "rotation_leakage", h.fmt_rows(agg, cols, 5), cols)


# ============================================================================ QR and MVTec AD 2 mechanism


def qr_and_ad2(w, h) -> None:
    rows = h.annotate(h.read_csv("mechanism/posthoc_qr_ablation.csv"), label_col="tag", budget_col=None)
    agg = h.dataset_macro(rows, ("method", "budget_n"), {"ortho_err": "orthonorm_err_max", "sin": "sin_theta_max",
                                                         "aupro5": "aupro_05_pct", "pixel_ap": "pixel_ap_pct"})
    idx = {(r["method"], r["budget_n"]): r for r in agg}
    out = []
    for (m, b), r in sorted(idx.items(), key=lambda kv: (kv[0][0], h.budget_key(kv[0][1]))):
        if m.endswith("-noQR"):
            continue
        n = idx[(m + "-noQR", b)]
        out.append({"method": m, "budget": b, "aupro5_qr": r["aupro5"], "aupro5_noqr": n["aupro5"],
                    "delta_pp": r["aupro5"] - n["aupro5"], "ortho_err_qr": r["ortho_err"], "ortho_err_noqr": n["ortho_err"]})
    cols = list(out[0])
    w.csv("tables", "qr_ablation", h.fmt_rows(out, cols, 4), cols)
    w.md("qr_ablation", "Is the load-time QR needed? (Stage 5, MVTec AD 2 public split)",
         ["Method", "Budget", "AUPRO@5 with QR", "without QR", "Difference (pp)", "Orthonormality error without QR"],
         [[h.display(r["method"]), h.budget_label(r["budget"]), h.r2(r["aupro5_qr"]), h.r2(r["aupro5_noqr"]),
           h.signed(r["delta_pp"]), h.r2(r["ortho_err_noqr"], 3)] for r in out],
         ["Orthonormality error = ||Q^T Q - I||_F (largest over the two scales), averaged over the 8 classes; it is 0 with QR.",
          "Quantization leaves the basis non-orthonormal, most for INT4 without rotation; QR removes that at load time "
          "(~1 ms, 0 bytes) so the complement score is a true squared distance. AUPRO changes by <= 0.12 pp except for "
          "the unrotated Comp-RTN4 at 64 KiB (-0.54 pp with QR on this split)."])

    mech = [r for r in h.annotate(h.read_csv("mechanism/posthoc_ad2_mechanism.csv"), label_col="variant", budget_col=None)
            if r["scale"] == "fused"]
    agg = h.dataset_macro(mech, ("method", "budget_n"), {"aupro5": "aupro_05_pct", "small": "aupro_small_pct",
                                                         "medium": "aupro_med_pct", "large": "aupro_large_pct",
                                                         "pixel_ap": "pixel_ap_pct"})
    bins = h.annotate(h.read_csv("mechanism/posthoc_ad2_pr_bins.csv"), label_col="variant", budget_col=None)
    bin_cols = [c for c in bins[0] if c.startswith("ap_bin_")]
    bagg = {(r["method"], r["budget_n"]): r for r in h.dataset_macro(bins, ("method", "budget_n"),
                                                                       {c: c for c in bin_cols})}
    for r in agg:
        r.update({c: bagg[(r["method"], r["budget_n"])][c] for c in bin_cols})
    agg.sort(key=lambda r: (r["method"].split("-")[0], -r["aupro5"]))
    cols = ["method", "budget_n", "aupro5", "small", "medium", "large", "pixel_ap"] + bin_cols + ["n_classes"]
    w.csv("tables", "ad2_mechanism", h.fmt_rows(agg, cols, 3), cols)
    w.md("ad2_mechanism", "Why MVTec AD 2 (public) reverses AUPRO: gains by defect size (Stage 5)",
         ["Method", "Columns", "AUPRO@5", "Small regions", "Medium", "Large", "Pixel AP"],
         [[h.display(r["method"]), h.budget_label(r["budget_n"]), h.r2(r["aupro5"]), h.r2(r["small"]), h.r2(r["medium"]),
           h.r2(r["large"]), h.r2(r["pixel_ap"])] for r in agg],
         ["FP32 rows: unquantized banks with the same columns as the 256 KiB INT8 banks, so quantization is ruled out.",
          "Truncating the PCA side raises AUPRO on the tiny regions that dominate AD 2 while Pixel AP drops: the "
          "detector changes ('detector shift'). The complement banks stay close to the full detector.",
          "Precision by score bin (ap_bin_*) is in ad2_mechanism.csv."])

    names = {"Bplus256": ("Comp-INT8", "256k"), "top8_256": ("PCA-INT8", "256k"), "DCT4full": ("Comp-DCT2D-RTN4", "full"),
             "FP16full": ("PCA-FP16", "full")}
    fid = []
    for rec in h.read_json("mechanism/posthoc_fidelity_bootstrap_256k.json"):
        a, b = re.match(r"posthoc_(?:dev_)?(\w+?)_vs_(\w+)$", rec["contrast"]).groups()
        ds, _, sub = rec["dataset"].partition("__")
        label = "Dev-27" if ds == "dev_mvtec_visa" else h.DATASET_LABEL.get(ds, ds) + (
            f" / {sub}" if sub not in ("", "all", "test_public") else (" public" if sub == "test_public" else ""))
        fid.append({"dataset": label, "method_a": names[a][0], "budget_a": names[a][1], "method_b": names[b][0],
                    "budget_b": names[b][1], "delta_pp": rec["delta_mean_pp"], "ci_low_pp": rec["ci95_low_pp"],
                    "ci_high_pp": rec["ci95_high_pp"], "verdict": h.VERDICT_MAP[rec["verdict_050pp"].split()[0]]})
    cols = list(fid[0])
    w.csv("tables", "fidelity_to_full_detector", h.fmt_rows(fid, cols, 3), cols)
    w.md("fidelity_to_full_detector", "How close does each 256 KiB bank stay to the full FP16 detector? (Stage 5)",
         ["Data", "Bank", "minus", "Delta AUPRO@5 (pp)", "95% CI", "Verdict"],
         [[r["dataset"], f"{h.display(r['method_a'])} @ {h.budget_label(r['budget_a'])}",
           f"{r['method_b']} @ {h.budget_label(r['budget_b'])}", h.signed(r["delta_pp"], 3),
           f"[{h.r2(r['ci_low_pp'], 3)}, {h.r2(r['ci_high_pp'], 3)}]", r["verdict"]] for r in fid],
         ["A bank that stays EQUIV to the full detector reproduces it; a large positive or negative delta means the "
          "detector itself changed (on AD 2, PCA-INT8 @ 256 KiB moves far above the full detector)."])

    ctrl = h.annotate(h.read_csv("mechanism/stage8_ad2_128k_fp32_control.csv"))
    agg = h.dataset_macro(ctrl, ("method", "budget_n"), {"aupro5": "aupro_05_pct", "small_aupro5": "small_aupro_05_pct",
                                                         "pixel_ap": "pixel_ap_pct"})
    cols = ["method", "budget_n", "aupro5", "small_aupro5", "pixel_ap", "n_classes"]
    w.csv("tables", "ad2_128k_fp32_control", h.fmt_rows(agg, cols, 3), cols)

    audit = h.read_json("ad2_private/ad2_public_classf1_audit.json")["summary"]
    rows = []
    for key, s in audit.items():
        p = h.parse_legacy(key)
        rows.append({"method": p.label, "budget": p.budget, "good_images_flagged_pct": s["mean_good_flagged_rate_pct"],
                     "defective_images_flagged_pct": s["mean_bad_flagged_rate_pct"], "class_f1": s["mean_class_f1_pct"],
                     "class_f1_flag_everything": s["mean_flag_all_f1_pct"], "seg_f1": s["mean_seg_f1_native_pct"]})
    cols = list(rows[0])
    w.csv("tables", "ad2_classf1_audit", h.fmt_rows(rows, cols, 2), cols)
    w.md("ad2_classf1_audit", "Why ClassF1 is not reported on MVTec AD 2 (audit on the public split)",
         ["Bank", "Good images flagged (%)", "Defective images flagged (%)", "ClassF1", "ClassF1 if everything is flagged",
          "SegF1"],
         [[f"{h.display(r['method'])} @ {h.budget_label(r['budget'])}", h.r2(r["good_images_flagged_pct"]),
           h.r2(r["defective_images_flagged_pct"]), h.r2(r["class_f1"]), h.r2(r["class_f1_flag_everything"]),
           h.r2(r["seg_f1"])] for r in rows],
         ["The benchmark's pixel threshold flags almost every normal image, so ClassF1 is within 0.25 pp of a detector "
          "that flags everything; it says nothing about the bank. AU-PRO@0.05 and SegF1 are reported instead."])

    srv = h.read_csv("ad2_private/mvtec_ad2_private_leaderboard_comparison.csv")
    rows = []
    for r in srv:
        p = h.parse_legacy(r["arm"])
        rows.append({"method": p.label, "budget": p.budget, "split": r["split"], "category": r["category"],
                     "aupro5": h.fnum(r["aupro_05_pct"]), "seg_f1": h.fnum(r["seg_f1_pct"]),
                     "rank_aupro5": r["rank_aupro_05"], "entries": r["total_entries"]})
    cols = list(rows[0])
    w.csv("tables", "ad2_private_server_per_class", rows, cols)


# ============================================================================ M3 bound, robustness, full frame


def m3_bound(w, h) -> dict:
    rows = h.annotate(h.read_csv("mechanism/stage8_postqr_leakage_dev27.csv"))
    out = defaultdict(lambda: {"cases": 0, "holds": 0, "build_ratio": [], "test_ratio": []})
    for r in rows:
        k = (r["method"], r["variant"], r["budget_n"])
        out[k]["cases"] += 1
        out[k]["holds"] += h.fnum(r["m3_bound_holds"]) == 1.0
        out[k]["build_ratio"].append(h.fnum(r["build_energy_ratio"]))
        out[k]["test_ratio"].append(h.fnum(r["test_energy_ratio"]))
    res = [{"method": m, "variant": v, "budget": b, "cases": d["cases"], "bound_holds": d["holds"],
            "build_energy_ratio": h.mean(d["build_ratio"]), "test_energy_ratio": h.mean(d["test_ratio"])}
           for (m, v, b), d in out.items()]
    res.sort(key=lambda r: (h.budget_key(r["budget"]), r["build_energy_ratio"]))
    cols = list(res[0])
    w.csv("tables", "postqr_leakage_m3", h.fmt_rows(res, cols, 4), cols)
    total = sum(r["cases"] for r in res)
    holds = sum(r["bound_holds"] for r in res)
    w.md("postqr_leakage_m3", "Post-QR leakage: the error bound (Theorem M3) and how much energy each INT4 codec leaks (Stage 8)",
         ["Method", "Variant", "Budget", "Bound holds", "Energy ratio on build normals", "on test normals"],
         [[h.display(r["method"]), r["variant"] or "-", h.budget_label(r["budget"]), f"{r['bound_holds']}/{r['cases']}",
           h.r2(r["build_energy_ratio"], 3), h.r2(r["test_energy_ratio"], 3)] for r in res],
         [f"Bound holds in {holds:,}/{total:,} Dev-27 class x codec x budget x scale cases.",
          "Energy ratio = complement energy of normal patches after decoding / before (1 = no leakage). The "
          "covariance-aware GPTQ codec leaks least; build and test normals agree, so it does not overfit."])
    return {"holds": holds, "total": total}


def robustness(w, h, dev_idx) -> None:
    out = []
    s3 = h.annotate(h.read_csv("robustness/stage3_nbuild.csv"), label_col="model", budget_col=None)
    groups = defaultdict(lambda: defaultdict(list))
    for r in s3:
        groups[(r["method"], r["budget_n"], r["n_build"])][r["seed"]].append(r)
    for (m, b, n), seeds in groups.items():
        vals = [h.eq_macro(rs, "aupro_05_pct") for rs in seeds.values()]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else math.nan
        out.append({"source": "Stage 3", "method": m, "budget": b, "n_build": n, "seeds": len(vals), "aupro5": mu,
                    "aupro5_sd_over_seeds": sd})
    s8 = h.annotate(h.read_csv("robustness/stage8_nbuild_s2_dev27.csv"), budget_col=None)
    groups = defaultdict(lambda: defaultdict(list))
    for r in s8:
        groups[(r["method"], r["budget_n"], r["n_build_target"])][r["nb_seed"]].append(r)
    for (m, b, n), seeds in groups.items():
        vals = [h.eq_macro(rs, "aupro_05_pct") for rs in seeds.values()]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else math.nan
        out.append({"source": "Stage 8", "method": m, "budget": b, "n_build": n, "seeds": len(vals), "aupro5": mu,
                    "aupro5_sd_over_seeds": sd})
    s9 = h.annotate(h.read_csv("stage9/stage9c_low_nbuild_stress.csv"))
    for r in s9:
        r["n_class"] = r["n_build"] if r["n_build"] in ("8", "16", "32") else "all"
    for r in _agg(h, s9, ("method", "budget_n", "n_class"), {"aupro5": "aupro_05_pct"}):
        out.append({"source": "Stage 9 (Pilot-8)", "method": r["method"], "budget": r["budget_n"], "n_build": r["n_class"],
                    "seeds": 1, "aupro5": r["aupro5"], "aupro5_sd_over_seeds": math.nan})
    out.sort(key=lambda r: (r["source"], r["method"], h.budget_key(r["budget"]),
                            int(r["n_build"]) if r["n_build"].isdigit() else 10 ** 6))
    cols = list(out[0])
    w.csv("tables", "robustness_nbuild", h.fmt_rows(out, cols, 3), cols)
    piv = defaultdict(dict)
    for r in out:
        if r["source"] != "Stage 9 (Pilot-8)":
            piv[(r["source"], r["method"], r["budget"])][r["n_build"]] = r
    ns = ["16", "64", "128"]
    body = []
    for (src, m, b), d in sorted(piv.items(), key=lambda kv: (kv[0][0], kv[0][1], h.budget_key(kv[0][2]))):
        full = dev_idx.get((m, "392+784", b))
        cells = [f"{h.r2(d[n]['aupro5'])} ± {h.r2(d[n]['aupro5_sd_over_seeds'], 2)}" if n in d else "" for n in ns]
        body.append([src, h.display(m), h.budget_label(b)] + cells + [h.r2(full["aupro5"]) if full else ""])
    w.md("robustness_nbuild", "Few normal images to build the bank (Dev-27, AUPRO@5, mean ± SD over 3 random subsets)",
         ["Run", "Method", "Budget", "N = 16", "N = 64", "N = 128", "All images (Stage 8 Table 8)"], body,
         ["N = number of defect-free images per class used to fit the PCA; the last column uses every training image.",
          "Stage 9 stress test with N = 8 / 16 / 32 on 8 pilot classes is in robustness_nbuild.csv."])


def fullframe(w, h, dev_idx) -> dict:
    rows = h.annotate(h.read_csv("external/mvtec_fullframe_results.csv"))
    agg = h.dataset_macro(rows, ("method", "budget_n"), {"kib": "raw_kib", "aupro5": "aupro_05_pct",
                                                         "pixel_ap": "pixel_ap_pct"})
    out = []
    for r in sorted(agg, key=lambda r: (r["method"], h.budget_key(r["budget_n"]))):
        cc = dev_idx.get((r["method"], "392+784", r["budget_n"]))
        out.append({"method": r["method"], "budget": r["budget_n"], "kib": r["kib"], "aupro5_full_frame": r["aupro5"],
                    "aupro5_center_crop": cc["aupro5_mvtec"] if cc else math.nan, "pixel_ap_full_frame": r["pixel_ap"]})
    audit = h.read_csv("external/mvtec_center_crop_gt_loss_audit.csv")
    lost = sum(int(r["regions_completely_lost"]) for r in audit)
    total = sum(int(r["orig_regions_total"]) for r in audit)
    area = h.mean([h.fnum(r["gt_area_lost_pct"]) for r in audit])
    cols = list(out[0])
    w.csv("tables", "mvtec_fullframe", h.fmt_rows(out, cols, 3), cols)
    w.csv("tables", "mvtec_center_crop_gt_loss", audit, list(audit[0]))
    w.md("mvtec_fullframe", "MVTec AD without the center crop (full frame, 15 classes)",
         ["Method", "Budget", "KiB", "AUPRO@5 full frame", "AUPRO@5 center crop (Dev-27 part)", "Pixel AP full frame"],
         [[h.display(r["method"]), h.budget_label(r["budget"]), h.r2(r["kib"]), h.r2(r["aupro5_full_frame"]),
           h.r2(r["aupro5_center_crop"]), h.r2(r["pixel_ap_full_frame"])] for r in out],
         [f"The center crop used on Dev-27 removes {lost} of {total:,} ground-truth defect regions completely "
          f"(mean {area:.2f} % of defect area per class, mvtec_center_crop_gt_loss.csv); full-frame results keep the "
          "same ranking.", "Empty center-crop cell = that bank is not part of Stage 8 Table 8."])
    return {r["method"] + "@" + r["budget"]: r for r in out}


# ============================================================================ class-level statistics, post-lock


def _key(h, arm: str, budget: str):
    """(method, budget, scales, variant) for an arm that may or may not carry a standard budget suffix."""
    try:
        return h.parse_key(f"{arm}_{budget}")
    except Exception:  # fixed-size floors such as floor_6k are not budget suffixes
        return h.parse_key(arm)


def _clean_class_id(name: str) -> str:
    parts = name.split("/")
    return f"{parts[-2]}/{parts[-1]}" if len(parts) >= 2 else name


def class_stats(w, h) -> None:
    rows = []
    sources = (
        ("Stage 8", "dev27/stage8_dev27_class_stats.json"),
        ("Stage 8C", "dev27/stage8c_dev27_rp_pca_class_stats.json"),
    )
    for src, rel in sources:
        for rec in h.read_json(rel):
            pa, pb = _key(h, rec["arm_a"], rec["budget_a"]), _key(h, rec["arm_b"], rec["budget_b"])
            rows.append({"source": src, "metric": rec["metric"], "method_a": pa[0], "scales_a": pa[2],
                         "budget_a": rec["budget_a"], "method_b": pb[0], "scales_b": pb[2],
                         "budget_b": rec["budget_b"], "mean_delta_pp": rec["obs_weighted_mean_pp"],
                         "bca_low_pp": rec["bca_ci95_low_pp"], "bca_high_pp": rec["bca_ci95_high_pp"],
                         "signflip_p": rec["signflip_p_two_sided"], "wins": rec["wins_gt_margin"],
                         "ties": rec["ties_within_margin"], "losses": rec["losses_lt_neg_margin"],
                         "best_class": _clean_class_id(rec["best_class"]),
                         "worst_class": _clean_class_id(rec["worst_class"])})
    cols = list(rows[0])
    w.csv("tables", "class_level_stats", h.fmt_rows(rows, cols, 4), cols)
    body = [[f"{h.with_scales(h.display(r['method_a']), r['scales_a'])} @ {h.budget_label(r['budget_a'])}",
             f"{h.with_scales(h.display(r['method_b']), r['scales_b'])} @ {h.budget_label(r['budget_b'])}",
             h.signed(r["mean_delta_pp"]), f"[{h.r2(r['bca_low_pp'])}, {h.r2(r['bca_high_pp'])}]",
             h.r2(r["signflip_p"], 4), f"{r['wins']}/{r['ties']}/{r['losses']}"]
            for r in rows if r["metric"] == "aupro_05_pct"]
    w.md("class_level_stats", "Class-level statistics on Dev-27 (27 classes as the unit, AUPRO@5)",
         ["A", "B", "Mean A - B (pp)", "BCa 95% CI", "Sign-flip p", "Classes W/T/L"], body,
         ["Treats each class as one observation (complements the image-level bootstrap). W/T/L = classes where A wins / "
          "ties / loses by more than 0.50 pp. Additional metrics (Image AUROC for Stage 8; Small-AUPRO@5 and Pixel AP "
          "for Stage 8C) are in class_level_stats.csv."])


def postlock(w, h) -> None:
    rows = h.annotate(h.read_csv("holdouts/stage7_postlock_per_cat.csv"))
    agg = h.dataset_macro(rows, ("dataset", "subset", "method", "budget_n"), {"aupro5": "aupro_05_pct",
                                                                             "pixel_ap": "pixel_ap_pct"})
    boot = {}
    for recs in h.read_json("holdouts/stage7_postlock_bootstrap.json").values():
        for rec in recs:
            m = re.match(r"POSTLOCK_(\w+?)_S2_vs_(\w+)$", rec["contrast"])
            if m:
                boot[(rec["dataset"], rec["subset"], m.group(1), m.group(2))] = rec
    out = []
    for r in sorted(agg, key=lambda r: (r["dataset"], r["subset"], r["method"], h.budget_key(r["budget_n"]))):
        out.append({"dataset": r["dataset"], "subset": r["subset"], "method": r["method"], "budget": r["budget_n"],
                    "aupro5": r["aupro5"], "pixel_ap": r["pixel_ap"], "n_classes": r["n_classes"]})
    cols = list(out[0])
    w.csv("tables", "postlock_stage7", h.fmt_rows(out, cols, 3), cols)
    brows = [{"dataset": k[0], "subset": k[1], "budget": k[2], "versus": k[3], "delta_pp": v["boot_mean_pp"],
              "ci_low_pp": v["ci95_low_pp"], "ci_high_pp": v["ci95_high_pp"]} for k, v in boot.items()]
    w.csv("tables", "postlock_stage7_bootstrap", h.fmt_rows(brows, list(brows[0]), 3), list(brows[0]))
    idx = {(r["dataset"], r["subset"], r["method"], r["budget"]): r for r in out}
    body = []
    for (ds, sub) in sorted({(r["dataset"], r["subset"]) for r in out}):
        g = lambda m, b: idx.get((ds, sub, m, b), {}).get("aupro5", math.nan)  # noqa: E731
        body.append([h.DATASET_LABEL.get(ds, ds) + ("" if sub in ("all", "test_public") else f" / {sub}"),
                     h.r2(g("PCA-FP16", "full")), h.r2(g("Comp-LDCT-GPTQ4", "full")), h.r2(g("Comp-DCT2D-RTN4", "64k")),
                     h.r2(g("Comp-LDCT-GPTQ4", "64k"))])
    w.md("postlock_stage7", "Stage 7 post-lock checks on the holdout sets (NOT BLIND), AUPRO@5",
         ["Data", "PCA-FP16 full", "Comp-LDCT-GPTQ4 ★ full", "Comp-DCT2D-RTN4 @64 KiB", "Comp-LDCT-GPTQ4 ★ @64 KiB"],
         body,
         ["NOT BLIND: these sets had already been opened in Stage 4, so the rows are a consistency check, not evidence.",
          "Bootstrap of Comp-LDCT-GPTQ4 against Comp-DCT2D-RTN4 / PCA-FP16 is in postlock_stage7_bootstrap.csv."])


# ============================================================================ Stage 9


def stage9(w, h) -> dict:
    ceil = h.annotate(h.read_csv("stage9/stage9_0_ceiling_dev27.csv"))
    agg = {(r["method"], r["budget_n"]): r for r in _agg(h, ceil, ("method", "budget_n"), DEV_METRICS)}
    summary = h.read_json("stage9/stage9_0_headroom_summary.json")["headroom_by_budget"]
    out = []
    for b in ("16k", "32k", "64k", "128k"):
        g = lambda m: agg[(m, b)]  # noqa: E731
        row = {"budget": b, "comp_int8": g("Comp-INT8")["aupro5"], "comp_ldct_rtn4": g("Comp-LDCT-RTN4")["aupro5"],
               "comp_ldct_gptq4": g("Comp-LDCT-GPTQ4")["aupro5"], "comp_fp32_oracle": g("Comp-FP32")["aupro5"],
               "pixel_ap_gptq4": g("Comp-LDCT-GPTQ4")["pixel_ap"], "pixel_ap_fp32": g("Comp-FP32")["pixel_ap"]}
        row["headroom_pp"] = row["comp_fp32_oracle"] - row["comp_ldct_gptq4"]
        if abs(row["headroom_pp"] - summary[b]["quant_headroom_fp32_minus_s2_pp"]) > 1e-9:
            raise AssertionError(f"Stage 9 headroom at {b} disagrees with the run summary")
        out.append(row)
    cols = list(out[0])
    w.csv("tables", "stage9_ceiling", h.fmt_rows(out, cols, 4), cols)
    w.md("stage9_ceiling", "Is there room left above the proposed INT4 codec? Quantization ceiling (Stage 9, Dev-27, AUPRO@5)",
         ["Budget", "Comp-INT8 ★", "Comp-LDCT-RTN4", "Comp-LDCT-GPTQ4 ★", "Comp-FP32 oracle (same columns)",
          "Headroom: oracle - GPTQ4 (pp)"],
         [[h.budget_label(r["budget"]), h.r2(r["comp_int8"]), h.r2(r["comp_ldct_rtn4"]), h.r2(r["comp_ldct_gptq4"]),
           h.r2(r["comp_fp32_oracle"]), h.signed(r["headroom_pp"], 3)] for r in out],
         ["The oracle keeps exactly the same complement columns unquantized, so the headroom is the most any better "
          "4-bit quantizer could gain at that budget. It is below 0.2 pp everywhere: the remaining loss at small "
          "budgets comes from keeping fewer columns, not from 4-bit rounding.",
          "Separate Stage 9 run (L4, batch 8); values differ from Table 8 by < 0.1 pp."])

    pilot = h.annotate(h.read_csv("stage9/stage9b_pilot_summary.csv"), budget_col="budget")
    lock = h.read_json("stage9/stage9_pilot_lock.json")
    pairs = {tuple(p) for p in lock["pilot_pairs"]}
    oracle = {r["budget_n"]: r for r in _agg(h, [r for r in ceil if (r["dataset"], r["category"]) in pairs
                                                 and r["method"] == "Comp-FP32"], ("budget_n",), DEV_METRICS)}
    prow = []
    for r in pilot:
        prow.append({"axis": r["axis"], "method": r["method"], "variant": r["variant"], "budget": r["budget_n"],
                     "aupro5": h.fnum(r["aupro_05_pct"]), "small_aupro5": h.fnum(r["small_aupro_05_pct"]),
                     "pixel_ap": h.fnum(r["pixel_ap_pct"]), "test_energy_ratio": h.fnum(r["test_energy_ratio"]),
                     "encode_ms_p95": h.fnum(r["encoding_ms_p95"])})
    for b, r in oracle.items():
        prow.append({"axis": "oracle", "method": "Comp-FP32", "variant": "", "budget": b, "aupro5": r["aupro5"],
                     "small_aupro5": r["small_aupro5"], "pixel_ap": r["pixel_ap"], "test_energy_ratio": math.nan,
                     "encode_ms_p95": math.nan})
    cols = list(prow[0])
    w.csv("tables", "stage9_pilot", h.fmt_rows(prow, cols, 3), cols)
    piv = defaultdict(dict)
    for r in prow:
        if r["axis"] in ("A_obj_init", "oracle") and (r["variant"] in ("", "initialised from RTN codes")):
            piv[(r["method"], r["variant"])][r["budget"]] = r
    order = ["Comp-FP32", "Comp-LDCT-ProjGPTQ4", "Comp-LDCT-DPLO4", "Comp-LDCT-CD4", "Comp-LDCT-GPTQ4", "Comp-LDCT-RTN4",
             "Comp-LDCT-Clip4"]
    body = []
    for (m, v), d in sorted(piv.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1])):
        body.append([h.display(m) + (" (oracle)" if m == "Comp-FP32" else "") + (f" ({v})" if v else "")]
                    + [h.r2(d[b]["aupro5"]) if b in d else "" for b in ("16k", "32k", "64k")]
                    + [h.r2(d["64k"]["encode_ms_p95"], 0) if "64k" in d and not math.isnan(d["64k"]["encode_ms_p95"]) else ""])
    w.md("stage9_pilot", "Stage 9 pilot: can a smarter INT4 optimiser beat GPTQ? (8 hardest classes, AUPRO@5)",
         ["Method", "16 KiB", "32 KiB", "64 KiB", "Extra encode time @64 KiB (ms, p95)"], body,
         ["Pilot-8 = the 8 classes with the largest headroom (mvtec_ad: screw, hazelnut, pill, toothbrush; visa: pcb4, "
          "macaroni2, cashew, pcb3), so gains here are an upper bound.",
          "Comp-LDCT-DPLO4 optimises the post-QR leakage directly but adds ~12 s per class for +0.03 pp at 64 KiB; "
          "Comp-LDCT-ProjGPTQ4 is free and best on this pilot, but was not run on all classes or holdouts. "
          "Neither replaces Comp-LDCT-GPTQ4.",
          "Solver and stability variants of Comp-LDCT-DPLO4 are in stage9_pilot.csv (variant column)."])

    cross = h.annotate(h.read_csv("stage9/stage9c_cross_family_dev27.csv"))
    cagg = _agg(h, cross, ("backbone_n", "method", "budget_n"), DEV_METRICS)
    cagg.sort(key=lambda r: (r["backbone_n"], h.budget_key(r["budget_n"]), -r["aupro5"]))
    cols = ["backbone_n", "method", "budget_n", "kib", "aupro5", "pixel_ap", "n_classes"]
    w.csv("tables", "stage9_cross_family", h.fmt_rows(cagg, cols, 3), cols)
    return {"ceiling": out, "pilot": piv}


# ============================================================================ cross-backbone extras, index


def cross_backbone_extra(w, h) -> None:
    s14 = [r for r in h.annotate(h.read_csv("robustness/stage3_s14.csv"), label_col="model", budget_col=None)]
    for r in s14:
        r["backbone_n"] = "DINOv2-S/14-reg4"
    agg = _agg(h, s14, ("method", "budget_n"), {"kib": "raw_kib", "aupro5": "aupro_05_pct", "pixel_ap": "pixel_ap_pct"})
    agg.sort(key=lambda r: (r["method"], h.budget_key(r["budget_n"])))
    cols = ["method", "budget_n", "kib", "aupro5", "pixel_ap", "n_classes"]
    w.csv("tables", "dinov2_s14_stage3", h.fmt_rows(agg, cols, 3), cols)

    rows = []
    names = {"minorS2": "Comp-LDCT-GPTQ4", "minorC1": "Comp-LDCT-RTN4", "minorRawRTN": "Comp-RTN4",
             "topS1": "PCA-LDCT-Clip4", "topS2": "PCA-LDCT-GPTQ4", "adaptiveS2": "Adapt-LDCT-GPTQ4",
             "adaptiveC1": "Adapt-LDCT-RTN4"}
    for rel, bb in (("robustness/stage8b_wrn50_bootstrap.json", "WideResNet-50"),
                    ("robustness/stage8b_clip_b16_bootstrap.json", "CLIP ViT-B/16")):
        for rec in h.read_json(rel):
            a, b = re.match(r".*_64k_(\w+)_vs_(\w+)$", rec["contrast"]).groups()
            rows.append({"backbone": bb, "blocks": "", "method_a": names[a], "method_b": names[b], "budget": "64k",
                         "delta_pp": rec["dev_equal_macro_mean_pp"], "ci_low_pp": rec["ci95_low_pp"],
                         "ci_high_pp": rec["ci95_high_pp"], "verdict": rec["verdict_050"].split()[0]})
    blk = {"mid": "5-8", "early": "1-4", "late": "8-11"}
    for rec in h.read_json("robustness/stage8b_dino_blocks_bootstrap.json"):
        between = re.match(r"BLK_(mid|early|late)_vs_(mid|early|late)_(S2_64k|FP16)$", rec["contrast"])
        within = re.match(r"BLK_(mid|early|late)_S2_vs_C1_64k$", rec["contrast"])
        if between:
            method, budget = ("PCA-FP16", "full") if between.group(3) == "FP16" else ("Comp-LDCT-GPTQ4", "64k")
            blocks, ma, mb = f"{blk[between.group(1)]} vs {blk[between.group(2)]}", method, method
        else:
            blocks, ma, mb, budget = blk[within.group(1)], "Comp-LDCT-GPTQ4", "Comp-LDCT-RTN4", "64k"
        rows.append({"backbone": "DINOv2-B/14-reg4", "blocks": blocks, "method_a": ma, "method_b": mb, "budget": budget,
                     "delta_pp": rec["dev_equal_macro_mean_pp"], "ci_low_pp": rec["ci95_low_pp"],
                     "ci_high_pp": rec["ci95_high_pp"], "verdict": rec["verdict_050"].split()[0]})
    summary = h.read_json("robustness/stage8b_cross_family_summary.json")
    for bb, d in summary["backbones"].items():
        for k, v in d.get("adaptive_route_counts", {}).items():
            rows.append({"backbone": h.parse_legacy("Bplus_full", backbone=bb).backbone, "blocks": "",
                         "method_a": f"adaptive rule chose {k}", "method_b": "", "budget": "", "delta_pp": float(v),
                         "ci_low_pp": math.nan, "ci_high_pp": math.nan, "verdict": "count of classes"})
    cols = list(rows[0])
    w.csv("tables", "cross_backbone_contrasts", h.fmt_rows(rows, cols, 3), cols)


def index(w, h, facts: dict) -> None:
    """ablations.md: one line per question, with the key numbers computed above."""
    hf, hp, st9 = facts["head_free"], facts["hyper"], facts["stage9"]
    gam = {r["setting"]: r["aupro5"] for r in hp if r["parameter"] == "GPTQ damping gamma"
           and r["method"] == "Comp-LDCT-GPTQ4" and r["budget"] == "64k"}
    tau = {r["setting"].split()[0]: r["aupro5"] for r in hp if r["parameter"] == "variance threshold tau"
           and r["method"] in ("Comp-LDCT-GPTQ4", "Adapt-LDCT-GPTQ4") and r["budget"] == "64k"}
    ceil = {r["budget"]: r["headroom_pp"] for r in st9["ceiling"]}
    lines = [
        ("Which part of the INT4 codec matters?", "Rotation before rounding and GPTQ both add accuracy at the same bytes.",
         "ablation_64k.md, rotation_64k.md, encoder_selection_stage7.md, encoder_selection_gates.md"),
        ("Why store the complement and not the PCA side?",
         "Cut to a budget, keeping the low-variance tail of the complement beats keeping the leading PCA directions, "
         "even without quantization.", "truncation_side.md, int4_side_full_rank.md, hypotheses_stage1.md"),
        ("Do extra heads (calibration, context, global) help?",
         f"Head-free {h.r2(hf['core']['aupro5'])} at {h.r2(hf['core']['kib'])} KiB; the best head reaches "
         f"{h.r2(hf['ctx']['aupro5'])} but needs {h.r2(hf['ctx']['kib'])} KiB.", "head_free_pipeline.md"),
        ("Why DINOv2 blocks 5-8?", f"Blocks 5-9 are higher on Dev-27 ({h.r2(hf['b59']['aupro5'])} vs "
         f"{h.r2(hf['core']['aupro5'])}); 5-8 were frozen before the blind sets. Early blocks are far worse.",
         "blocks_5_8_vs_5_9.md, cross_backbone.md"),
        ("Are the hyper-parameters tuned?", "GPTQ damping 0 ... 1: "
         f"{h.r2(min(gam.values()))}-{h.r2(max(gam.values()))} AUPRO@5; tau 0.98 / 0.99 / 0.995: "
         f"{h.r2(tau['0.98'])} / {h.r2(tau['0.99'])} / {h.r2(tau['0.995'])} (at 0.95 and below the adaptive rule "
         "switches to the PCA side); a 3x3 blur and 0.4/0.6 fusion are near the best tested settings.",
         "hyperparameter_sensitivity.md"),
        ("How to split bytes between scales / which columns?", "Alternatives gain up to ~0.75 pp AUPRO@5 at 64 KiB but "
         "lose Pixel AP; INCONC at 64 KiB, EQUIV at 128 KiB, so the simple default stays.", "column_allocation.md"),
        ("Is the load-time QR needed?", "It restores an orthonormal basis for ~1 ms and 0 bytes.", "qr_ablation.md"),
        ("Why does MVTec AD 2 (public) reverse AUPRO?", "PCA-side truncation shifts the detector towards tiny regions; "
         "FP32 banks show the same effect.", "ad2_mechanism.md, fidelity_to_full_detector.md, ad2_classf1_audit.md"),
        ("Does the error bound hold?", f"{facts['m3']['holds']:,}/{facts['m3']['total']:,} Dev-27 cases.",
         "postqr_leakage_m3.md"),
        ("Few normal images?", "Accuracy changes little from 16 to 128 build images.", "robustness_nbuild.md"),
        ("Does the center crop hide defects?", "Full-frame MVTec AD keeps the same ranking.", "mvtec_fullframe.md"),
        ("Can a better 4-bit optimiser beat GPTQ?", "Headroom to the unquantized oracle: "
         + " / ".join(f"{h.signed(ceil[b], 3)} pp @ {b[:-1]} KiB" for b in ("16k", "32k", "64k", "128k")) + ".",
         "stage9_ceiling.md, stage9_pilot.md"),
        ("Are the wins per class or driven by a few classes?", "Class-level BCa intervals, sign-flip p-values, W/T/L.",
         "class_level_stats.md"),
    ]
    body = [[q, a, ", ".join(f"[{t.strip()}]({t.strip()})" for t in tabs.split(","))] for q, a, tabs in lines]
    w.md("ablations", "Ablations and robustness: question -> answer -> table",
         ["Question", "Short answer (Dev-27 unless stated)", "Tables"], body,
         ["Every number above is computed from data/ by scripts/build_results.py."])


def stage7_gates(w, h) -> None:
    dec = h.read_json("dev27/stage7_dev27_decision.json")
    cands = {k: h.parse_legacy(k).label for k in dec["candidates"]}
    rows = []
    for gate, label in GATES.items():
        row = {"gate": label}
        for k, name in cands.items():
            row[name] = "pass" if dec["candidates"][k]["gates"][gate] else "FAIL"
        rows.append(row)
    rows.append({"gate": "passes every gate", **{name: "yes" if dec["candidates"][k]["passed_all_gates"] else "no"
                                                 for k, name in cands.items()}})
    cols = ["gate"] + list(cands.values())
    w.csv("tables", "encoder_selection_gates", rows, cols)
    w.md("encoder_selection_gates", "Stage 7 pre-registered promotion gates for a new INT4 codec",
         ["Gate"] + [h.display(c) for c in cands.values()], [[r[c] for c in cols] for r in rows],
         [f"Decision: {h.display(cands[dec['selected_arm']])} was promoted; candidates were compared with the first INT4 "
          "codec (Comp-DCT2D-RTN4). Gates were written before the Dev-27 run (protocol sc203-stage7-v3.1)."])


def kolektor_rp_pca(w, h) -> None:
    rows = []
    for rec in h.read_json("external/stage8c_kolektor_rp_pca_bootstrap.json")["contrasts"]:
        a, b = h.parse_key(rec["tag_a"]), h.parse_key(rec["tag_b"])
        rows.append({"metric": rec["metric"], "method_a": a[0], "budget_a": a[1], "method_b": b[0], "budget_b": b[1],
                     "obs_delta_pp": rec["obs_delta_pp"], "boot_delta_pp": rec["boot_mean_pp"],
                     "ci_low_pp": rec["ci95_low_pp"], "ci_high_pp": rec["ci95_high_pp"],
                     "verdict": h.VERDICT_MAP[rec["verdict_050"].split()[0]], "role": rec["role"]})
    cols = list(rows[0])
    w.csv("tables", "kolektor_rp_pca_contrasts", h.fmt_rows(rows, cols, 3), cols)


def write_all(w, h, dev: list[dict]) -> dict:
    dev_idx = {(r["method"], r["scales"], r["budget"]): r for r in dev}
    facts = {"head_free": head_free(w, h), "hyper": hyperparameters(w, h, dev_idx)}
    allocation(w, h)
    truncation_side(w, h)
    qr_and_ad2(w, h)
    facts["m3"] = m3_bound(w, h)
    robustness(w, h, dev_idx)
    facts["fullframe"] = fullframe(w, h, dev_idx)
    class_stats(w, h)
    postlock(w, h)
    facts["stage9"] = stage9(w, h)
    cross_backbone_extra(w, h)
    stage7_gates(w, h)
    kolektor_rp_pca(w, h)
    index(w, h, facts)
    return facts
