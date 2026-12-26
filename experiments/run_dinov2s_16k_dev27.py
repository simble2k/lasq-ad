r"""
Kaggle GPU T4 x2 (auto-parallel) / T4 x1 script for missing Table 3 Dev-27 cells:
DINOv2-S/14 (vit_small_patch14_reg4_dinov2.lvd142m, 392+784 px, blocks 5..8 mean, D=384)
on Dev-27 (MVTec AD 15 + VisA 12, 100%-train, full-frame, 256x256 exact protocol).

Runs all 6 DINOv2-S/14 arms in ONE single forward pass per class (mirroring Track 1 of
`kaggle_tier5_realiad_followup.py` and exact Dev-27 parity):
  1. s14_pca_fp16      : uncompressed PCA-FP16 (parity anchor vs 82.7% in Table 3)
  2. s14_lasq_full     : Comp-LDCT-GPTQ4 @ 64 KiB cap (full complement ~36.8 KiB; parity anchor vs 82.6%)
  3. s14_pca_gptq4_64k : PCA-LDCT-GPTQ4  @ 64 KiB (principal-side check on Dev-27)
  4. s14_lasq_16k      : Comp-LDCT-GPTQ4 @ 16 KiB (fills missing Table 3 Dev-27 cell)
  5. s14_rtn4_peak_16k : Comp-LDCT-RTN4  @ 16 KiB (fills missing Table 3 Dev-27 cell)
  6. s14_oracle_16k    : Comp-FP32 same-column oracle @ 16 KiB (reference)

Runtime: ~6-10 min on Kaggle GPU T4 x2 (MVTec GPU 0 / VisA GPU 1) or ~12-18 min on T4 x1.
Outputs `/kaggle/working/tier5_dinov2s_16k_dev27.zip`:
  - `per_class.csv`
  - `summary.json` (dataset means, Dev-27 50/50 macro means, parity checks, paired Wilcoxon/Holm)
  - `summary.md` (ready-to-paste Markdown + LaTeX rows for Table 3)
  - `checkpoints/{dataset}/{category}.json`
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
from time import perf_counter
from typing import Any
import zipfile

import numpy as np
import torch

REPO_URLS = (
    "https://github.com/simble2k/lasq-ad.git",
)
REPO_DIR = Path("/tmp/lasq-ad")
DATA_TMP = Path("/tmp/sc203_dev27_data")
IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("/content")
OUT_DIR = WORK_ROOT / "tier5_dinov2s_16k_dev27"
OUT_ZIP = WORK_ROOT / "tier5_dinov2s_16k_dev27.zip"

S14_ARMS: tuple[dict[str, Any], ...] = (
    {"arm": "s14_pca_fp16",      "recipe": "PCA-FP16",        "budget_kib": None, "bits": 16, "solver": "pca_fp16",       "group": "s14_ref"},
    {"arm": "s14_lasq_full",     "recipe": "Comp-LDCT-GPTQ4", "budget_kib": 64.0, "bits": 4,  "solver": "sc203_gptq4",    "group": "s14_full"},
    {"arm": "s14_pca_gptq4_64k", "recipe": "PCA-LDCT-GPTQ4",  "budget_kib": 64.0, "bits": 4,  "solver": "sc203_pca_gptq", "group": "s14_full"},
    {"arm": "s14_lasq_16k",      "recipe": "Comp-LDCT-GPTQ4", "budget_kib": 16.0, "bits": 4,  "solver": "sc203_gptq4",    "group": "s14_16k"},
    {"arm": "s14_rtn4_peak_16k", "recipe": "Comp-LDCT-RTN4",  "budget_kib": 16.0, "bits": 4,  "solver": "sc203_rtn4",     "group": "s14_16k"},
    {"arm": "s14_oracle_16k",    "recipe": "FP32_ORACLE",     "budget_kib": 16.0, "bits": 32, "solver": "fp32_oracle",    "group": "s14_16k", "match_arm": "s14_lasq_16k"},
)

EXPECTED_DEV27_PARITY: dict[str, float] = {
    "s14_pca_fp16": 82.66,
    "s14_lasq_full": 82.58,
}


def ensure_deps_and_repo(repo_dir_override: Path | None = None, *, install_deps: bool = True) -> Path:
    local_checkout = Path(__file__).resolve().parents[1]
    if repo_dir_override is not None:
        repo_dir = repo_dir_override
    elif (local_checkout / "lasq_ad" / "features.py").is_file():
        repo_dir = local_checkout
    else:
        repo_dir = REPO_DIR
    if install_deps and repo_dir_override is None and repo_dir == REPO_DIR:
        for pkg in ("timm", "huggingface_hub", "scipy"):
            try:
                __import__(pkg)
            except ImportError:
                print(f"Installing {pkg} ...", flush=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

    if not (repo_dir / "lasq_ad" / "features.py").is_file():
        if repo_dir_override is not None and repo_dir.exists():
            raise FileNotFoundError(f"No lasq_ad/ package in --repo-dir {repo_dir}: update that checkout or drop the option")
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        last_err = None
        for url in REPO_URLS:
            try:
                print(f"Cloning {url} -> {repo_dir} ...", flush=True)
                subprocess.run(["git", "clone", "--depth", "1", url, str(repo_dir)], check=True)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"Could not clone repo from {REPO_URLS}: {last_err}")

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return repo_dir


def download_file(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 1024 * 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...", flush=True)
    subprocess.run(["curl", "-fL", "-C", "-", "--progress-bar", "-o", str(dst), url], check=True)
    return dst


def ensure_datasets(find_mvtec_root, find_visa_root, datasets: list[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    search_roots = [INPUT_ROOT, DATA_TMP, Path("./datasets"), Path.cwd(), Path.cwd().parent]

    if "mvtec_ad" in datasets:
        root = find_mvtec_root(search_roots)
        if root is None:
            mv_dir = DATA_TMP / "mvtec_ad"
            mv_dir.mkdir(parents=True, exist_ok=True)
            tar_path = DATA_TMP / "mvtec_anomaly_detection.tar.xz"
            try:
                download_file(
                    "https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/download/420938113-1629960298/mvtec_anomaly_detection.tar.xz",
                    tar_path,
                )
            except Exception as exc:
                print(f"[MVTec AD] Primary URL failed ({exc}), trying HuggingFace ...", flush=True)
                from huggingface_hub import hf_hub_download
                tar_path = Path(hf_hub_download(
                    repo_id="ProgrammerGnome/MVTecAD",
                    filename="mvtec_anomaly_detection.tar.xz",
                    repo_type="dataset",
                    local_dir=str(DATA_TMP / "_hf_mvtec"),
                ))
            print("[MVTec AD] Extracting ...", flush=True)
            with tarfile.open(tar_path, "r:xz") as tf:
                tf.extractall(mv_dir)
            tar_path.unlink(missing_ok=True)
            root = find_mvtec_root([mv_dir])
            if root is None:
                raise RuntimeError("MVTec AD extracted but root could not be located.")
        roots["mvtec_ad"] = root

    if "visa" in datasets:
        root = find_visa_root(search_roots)
        if root is None:
            vs_dir = DATA_TMP / "visa"
            vs_dir.mkdir(parents=True, exist_ok=True)
            tar_path = download_file(
                "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
                DATA_TMP / "VisA_20220922.tar",
            )
            print("[VisA] Extracting ...", flush=True)
            with tarfile.open(tar_path, "r:*") as tf:
                tf.extractall(vs_dir)
            tar_path.unlink(missing_ok=True)
            root = find_visa_root([vs_dir])
            if root is None:
                raise RuntimeError("VisA extracted but root could not be located.")
        roots["visa"] = root

    return roots


def prewarm_dinov2_s(load_dinov2_encoder) -> None:
    print("Pre-warming DINOv2-S/14-reg4 weights on CPU ...", flush=True)
    enc = load_dinov2_encoder(arch="s14", device=torch.device("cpu"), max_block=8)
    del enc
    gc.collect()


def compute_normal_energy_ratio(loaded_bank: dict[str, Any], spectra: list, covs_f64: list[torch.Tensor]) -> float:
    ratios = []
    for head, sp, cov_f64 in zip(loaded_bank["heads"], spectra, covs_f64):
        d, m_s = int(head["dim"]), int(head["m"])
        c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)
        q_d = head["Q"].detach().cpu().double()
        if head["side"] == "minor":
            if m_s == 0:
                ratios.append(0.0)
                continue
            u_true = sp.evecs[:, d - m_s : d].detach().cpu().double()
            exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
            post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
            ratios.append(post_e / max(exact_e, 1e-12))
        else:
            tr_c = float(torch.trace(c_d).item())
            u_true = sp.evecs[:, :m_s].detach().cpu().double()
            exact_res = max(tr_c - float(torch.trace(u_true.T @ c_d @ u_true).item()), 0.0)
            post_res = max(tr_c - float(torch.trace(q_d.T @ c_d @ q_d).item()), 0.0)
            ratios.append(post_res / max(exact_res, 1e-12))
    return round(float(np.mean(ratios)), 4)


@torch.no_grad()
def extract_single_pass_s14(
    train_paths: list[Path],
    test_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
    ev_threshold: float = 0.99,
) -> tuple[list, list[torch.Tensor], list[torch.Tensor]]:
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches
    from experiments.streaming_pca import OnlineCovAccumulator

    in_dtype = torch.float16 if device.type == "cuda" else torch.float32
    all_indices = list(BLOCKS)
    accs: list[OnlineCovAccumulator | None] = [None, None]

    for b392, b784 in _iter_batches(train_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392_raw = encoder.forward_intermediates(
            b392.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
            indices=all_indices, norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        lv392 = [t[0] for t in lv392_raw]
        lv784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
            indices=all_indices, norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        tok392 = (sum(t.float() for t in lv392) / float(len(lv392))).to(dtype=in_dtype)
        tok784 = (sum(t.float() for t in lv784) / float(len(lv784))).to(dtype=in_dtype)
        for s_idx, tok in enumerate((tok392, tok784)):
            if accs[s_idx] is None:
                accs[s_idx] = OnlineCovAccumulator(int(tok.shape[-1]), device=device)
            accs[s_idx].update(tok)

    spectra, covs = [], []
    for acc in accs:
        assert acc is not None
        sp, cov = acc.finalize(ev_threshold=ev_threshold)
        spectra.append(sp)
        covs.append(cov)

    t392_chunks, t784_chunks = [], []
    for b392, b784 in _iter_batches(test_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392_raw = encoder.forward_intermediates(
            b392.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
            indices=all_indices, norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        lv392 = [t[0] for t in lv392_raw]
        lv784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=in_dtype, non_blocking=(device.type == "cuda")),
            indices=all_indices, norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        t392_chunks.append((sum(t.float() for t in lv392) / float(len(lv392))).half().cpu())
        t784_chunks.append((sum(t.float() for t in lv784) / float(len(lv784))).half().cpu())

    return spectra, covs, [torch.cat(t392_chunks, dim=0), torch.cat(t784_chunks, dim=0)]


def build_s14_banks(
    spectra: list,
    covs_f64: list[torch.Tensor],
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    from lasq_ad.bank import encode_bank, load_bank

    banks: dict[str, dict[str, Any]] = {}
    metas: dict[str, dict[str, Any]] = {}
    cols_by_arm: dict[str, list[int]] = {}

    for spec in S14_ARMS:
        arm = spec["arm"]
        recipe = spec["recipe"]
        budget_kib = spec["budget_kib"]
        t0 = perf_counter()

        if recipe == "FP32_ORACLE":
            cols_s = cols_by_arm[spec["match_arm"]]
            heads = []
            max_ortho = 0.0
            for sp, m_s in zip(spectra, cols_s):
                d = int(sp.dim)
                u_true = sp.evecs[:, d - m_s : d].detach().cpu().float().to(device).contiguous()
                mu_f32 = sp.mu.detach().cpu().to(torch.float16).float().to(device)
                if m_s > 0:
                    oe = float(torch.linalg.matrix_norm(u_true.T @ u_true - torch.eye(m_s, device=device), ord="fro").item())
                    max_ortho = max(max_ortho, oe)
                heads.append({"mu": mu_f32, "Q": u_true, "side": "minor", "dim": d, "m": int(m_s), "codec": "fp32"})
            raw_bytes = sum(2 * int(sp.dim) + 4 * int(sp.dim) * int(m) for sp, m in zip(spectra, cols_s))
            banks[arm] = {"header": {"sw": [0.4, 0.6]}, "heads": heads}
            metas[arm] = {
                "raw_bytes": int(raw_bytes),
                "cols_per_scale": [int(c) for c in cols_s],
                "k_top_per_scale": [int(sp.k_top) for sp in spectra],
                "sides": "minor+minor",
                "build_energy_ratio": 1.0,
                "orthonorm_fro_err": round(max_ortho, 6),
                "encode_ms": round((perf_counter() - t0) * 1000.0, 3),
                "load_ms": 0.0,
            }
        else:
            side_override = "minor" if recipe.startswith("Comp-") else "top"
            enc_kwargs: dict[str, Any] = {"budget_kib": budget_kib, "side_mode": side_override}
            if recipe != "PCA-FP16":
                enc_kwargs["covs"] = covs_f64
            enc = encode_bank(spectra, recipe, **enc_kwargs)
            encode_ms = (perf_counter() - t0) * 1000.0
            loaded = load_bank(enc["payload"], device=device, true_bases=enc["true_bases"], compute_diagnostics=True)
            cols_by_arm[arm] = [int(c) for c in enc["cols_per_scale"]]
            max_ortho = max(float(dg["orthonorm_fro_err"]) for dg in loaded["diagnostics"])
            banks[arm] = loaded
            metas[arm] = {
                "raw_bytes": int(enc["raw_bytes"]),
                "cols_per_scale": [int(c) for c in enc["cols_per_scale"]],
                "k_top_per_scale": [int(sp.k_top) for sp in spectra],
                "sides": "+".join(enc["sides_per_scale"]),
                "build_energy_ratio": compute_normal_energy_ratio(loaded, spectra, covs_f64),
                "orthonorm_fro_err": round(max_ortho, 6),
                "encode_ms": round(encode_ms, 3),
                "load_ms": round(float(loaded["load_ms"]), 3),
            }
    return banks, metas


def paired_stats_family(
    diffs_by_name: dict[str, np.ndarray],
    *,
    margin_pp: float = 0.50,
    n_boot: int = 10_000,
    seed: int = 203,
) -> dict[str, dict[str, Any]]:
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    raw_p: dict[str, float] = {}
    out: dict[str, dict[str, Any]] = {}

    for name, diff in diffs_by_name.items():
        d = np.asarray(diff, dtype=np.float64)
        n = len(d)
        mean_d = float(np.mean(d))
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = d[idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        p_val = 1.0 if np.allclose(d, 0.0) else float(wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
        raw_p[name] = p_val
        out[name] = {
            "delta_pp": round(mean_d, 4),
            "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "won": int(np.sum(d > 0.0)),
            "total": int(n),
            "p_raw": p_val,
        }

    m_tests = len(raw_p)
    order = sorted(raw_p.keys(), key=lambda k: raw_p[k])
    running_max = 0.0
    for rank, k in enumerate(order):
        p_adj = min(1.0, raw_p[k] * (m_tests - rank))
        running_max = max(running_max, p_adj)
        out[k]["p_holm"] = round(running_max, 6)
        lo, hi = out[k]["ci95"]
        if lo >= -margin_pp and hi <= margin_pp:
            verdict = "equivalent"
        elif running_max < 0.05 and (lo > 0.0 or hi < 0.0):
            verdict = "win" if out[k]["delta_pp"] > 0 else "loss"
        else:
            verdict = "inconclusive"
        out[k]["verdict"] = verdict
    return out


def run_worker(
    datasets: list[str],
    gpu_id: int,
    *,
    smoke_test: bool,
    batch_size: int,
    workers: int,
    no_resume: bool,
) -> list[dict]:
    from lasq_ad.features import load_dinov2_encoder
    from lasq_ad.metrics import ExtendedLocalization
    from lasq_ad.scoring import score_multiscale_bank
    from experiments.datasets.mvtec_visa import (
        EXPECTED_OFFICIAL_TRAIN_TOTALS,
        MVTEC_CATEGORIES,
        VISA_CATEGORIES,
        count_train_images,
        find_mvtec_root,
        find_visa_root,
        load_mvtec_category,
        load_visa_category,
    )
    from experiments.run_ablation_100pct import _eval_scores_and_maps

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available() and gpu_id >= 0:
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    tag = f"[{'+'.join(datasets)} | {device}]"
    print(f"{tag} Starting DINOv2-S/14 Dev-27 run ...", flush=True)
    roots = ensure_datasets(find_mvtec_root, find_visa_root, datasets)
    if not smoke_test:
        for ds in datasets:
            tot = sum(count_train_images(ds, roots[ds]).values())
            exp = EXPECTED_OFFICIAL_TRAIN_TOTALS[ds]
            if tot != exp:
                raise RuntimeError(f"Train count mismatch for {ds}: {tot} != {exp}")

    encoder = load_dinov2_encoder(arch="s14", device=device, max_block=8)
    collected: list[dict] = []

    for ds in datasets:
        cats = (["leather"] if ds == "mvtec_ad" else ["cashew"]) if smoke_test else list(
            MVTEC_CATEGORIES if ds == "mvtec_ad" else VISA_CATEGORIES
        )
        loader = load_mvtec_category if ds == "mvtec_ad" else load_visa_category

        for idx, cat in enumerate(cats, 1):
            ckpt = OUT_DIR / "checkpoints" / ds / f"{cat}.json"
            if ckpt.is_file() and not no_resume:
                saved = json.loads(ckpt.read_text(encoding="utf-8"))
                collected.extend(saved["rows"])
                print(f"{tag} [{ds} {idx}/{len(cats)}] {cat}: resumed ({len(saved['rows'])} rows)", flush=True)
                continue

            t0 = perf_counter()
            split = loader(roots[ds], cat, mask_size=(256, 256))
            spectra, covs_f64, test_tokens = extract_single_pass_s14(
                split.train_paths, split.test_paths, encoder, device,
                batch_size=batch_size, workers=workers,
            )
            banks, metas = build_s14_banks(spectra, covs_f64, device)
            evaluator = ExtendedLocalization(split.masks)

            rows_cls: list[dict] = []
            for spec in S14_ARMS:
                arm = spec["arm"]
                meta = metas[arm]
                img_scores, maps = score_multiscale_bank(test_tokens, banks[arm], device, out_size=(256, 256))
                c0, c1 = meta["cols_per_scale"][0], meta["cols_per_scale"][1]
                ev = _eval_scores_and_maps(
                    arm, split.dataset, split.category, img_scores, maps,
                    meta["raw_bytes"], 0, meta["load_ms"],
                    hashlib.sha256(f"{ds}:{cat}:{arm}".encode()).hexdigest()[:16],
                    c0, c1, meta["sides"], 0.0,
                    meta["orthonorm_fro_err"], meta["build_energy_ratio"], True,
                    split, evaluator, device, out_size=(256, 256),
                )
                rows_cls.append({
                    "dataset": ds,
                    "cls": cat,
                    "arm": arm,
                    "group": spec["group"],
                    "bits": spec["bits"],
                    "solver": spec["solver"],
                    "budget_kib": spec["budget_kib"] if spec["budget_kib"] is not None else "",
                    "kib": round(meta["raw_bytes"] / 1024.0, 2),
                    "aupro_05_pct": ev["aupro_05_pct"],
                    "aupro_30_pct": ev["aupro_30_pct"],
                    "pixel_ap_pct": ev["pixel_ap_pct"],
                    "image_auroc_pct": ev["image_auroc_pct"],
                    "cols_392": c0,
                    "cols_784": c1,
                    "k_top_392": meta["k_top_per_scale"][0],
                    "k_top_784": meta["k_top_per_scale"][1],
                    "build_energy_ratio": meta["build_energy_ratio"],
                    "encode_ms": meta["encode_ms"],
                    "load_ms": meta["load_ms"],
                })

            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = ckpt.with_suffix(".tmp")
            tmp_ckpt.write_text(json.dumps({"dataset": ds, "cls": cat, "rows": rows_cls}, indent=2), encoding="utf-8")
            tmp_ckpt.replace(ckpt)
            collected.extend(rows_cls)

            by_a = {r["arm"]: r["aupro_05_pct"] for r in rows_cls}
            print(
                f"{tag} [{ds} {idx}/{len(cats)}] {cat} ({perf_counter()-t0:.1f}s): "
                f"fp16={by_a['s14_pca_fp16']:.2f}, full={by_a['s14_lasq_full']:.2f}, "
                f"16k_gptq={by_a['s14_lasq_16k']:.2f}, 16k_rtn={by_a['s14_rtn4_peak_16k']:.2f}",
                flush=True,
            )
            del spectra, covs_f64, test_tokens, banks
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return collected


def aggregate_and_write(all_rows: list[dict], *, elapsed_min: float, smoke_test: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "per_class.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    arms = [s["arm"] for s in S14_ARMS]
    means: dict[str, dict[str, Any]] = {}
    for arm in arms:
        sub = [r for r in all_rows if r["arm"] == arm]
        mv = [r for r in sub if r["dataset"] == "mvtec_ad"]
        vs = [r for r in sub if r["dataset"] == "visa"]
        entry: dict[str, Any] = {}
        for m in ("kib", "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct", "cols_392", "cols_784", "build_energy_ratio", "encode_ms"):
            mv_m = float(np.mean([float(r[m]) for r in mv])) if mv else 0.0
            vs_m = float(np.mean([float(r[m]) for r in vs])) if vs else 0.0
            dev_m = 0.5 * (mv_m + vs_m) if (mv and vs) else (mv_m or vs_m)
            entry[m] = {"mvtec_ad": round(mv_m, 4), "visa": round(vs_m, 4), "dev27_macro": round(dev_m, 4)}
        means[arm] = entry

    parity = {}
    for arm, exp in EXPECTED_DEV27_PARITY.items():
        obs = means[arm]["aupro_05_pct"]["dev27_macro"]
        parity[arm] = {"observed": round(obs, 3), "expected": exp, "delta_pp": round(obs - exp, 3)}

    # Paired class-level stats across all 27 classes
    by_key = {(r["dataset"], r["cls"], r["arm"]): float(r["aupro_05_pct"]) for r in all_rows}
    classes = sorted({(r["dataset"], r["cls"]) for r in all_rows})
    def _diff(a: str, b: str) -> np.ndarray:
        return np.array([by_key[(d, c, a)] - by_key[(d, c, b)] for d, c in classes], dtype=np.float64)

    paired = paired_stats_family({
        "s14_lasq_full_minus_pca_fp16": _diff("s14_lasq_full", "s14_pca_fp16"),
        "s14_lasq_16k_minus_rtn4_peak_16k": _diff("s14_lasq_16k", "s14_rtn4_peak_16k"),
        "s14_lasq_16k_minus_oracle_16k": _diff("s14_lasq_16k", "s14_oracle_16k"),
        "s14_lasq_full_minus_lasq_16k": _diff("s14_lasq_full", "s14_lasq_16k"),
    })

    summary = {
        "smoke_test": smoke_test,
        "elapsed_min": round(elapsed_min, 2),
        "n_classes": len(classes),
        "env": {"python": platform.python_version(), "torch": torch.__version__},
        "means": means,
        "parity_check": parity,
        "paired_stats": paired,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Tier 5 Follow-Up: DINOv2-S/14 on Dev-27 (Completing Table 3)",
        "",
        f"- Classes: `{len(classes)}` | Elapsed: `{elapsed_min:.2f} min` | Smoke: `{smoke_test}`",
        "",
        "## Dev-27 Macro Means (50/50 MVTec AD + VisA)",
        "| Arm | KiB | Cols (392/784) | MVTec AUP@5 | VisA AUP@5 | **Dev-27 AUP@5** | Pix.AP | I-AUC | Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        e = means[arm]
        md.append(
            f"| `{arm}` | {e['kib']['dev27_macro']:.1f} | "
            f"{e['cols_392']['dev27_macro']:.0f}/{e['cols_784']['dev27_macro']:.0f} | "
            f"{e['aupro_05_pct']['mvtec_ad']:.2f} | {e['aupro_05_pct']['visa']:.2f} | "
            f"**{e['aupro_05_pct']['dev27_macro']:.2f}** | "
            f"{e['pixel_ap_pct']['dev27_macro']:.2f} | {e['image_auroc_pct']['dev27_macro']:.2f} | "
            f"{e['build_energy_ratio']['dev27_macro']:.2f}x |"
        )
    md += [
        "",
        "## Parity Check vs. Locked Dev-27 DINOv2-S",
        "| Arm | Observed | Expected | Delta (pp) |",
        "|---|---:|---:|---:|",
    ]
    for arm, p in parity.items():
        md.append(f"| `{arm}` | {p['observed']:.2f} | {p['expected']:.2f} | {p['delta_pp']:+.3f} |")

    md += [
        "",
        "## Paired Wilcoxon + Holm + 10k Bootstrap (27 classes, +/-0.50 pp margin)",
        "| Contrast | Delta (pp) | 95% CI | Won | Holm p | Verdict |",
        "|---|---:|---|---:|---:|---|",
    ]
    for k, st in paired.items():
        md.append(
            f"| `{k}` | {st['delta_pp']:+.2f} | [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] | "
            f"{st['won']}/{st['total']} | {st['p_holm']:.4f} | {st['verdict']} |"
        )

    md += [
        "",
        "## Ready-to-Paste Table 3 Rows (Dev-27 column filled)",
        "```latex",
        f"PCA-FP16 (uncompressed) & 443.4 & {means['s14_pca_fp16']['aupro_05_pct']['dev27_macro']:.1f} & 88.0 & 39.8 & 86.7\\\\",
        f"Full complement (\\ours{{}}, no cap) & 36.2 & {means['s14_lasq_full']['aupro_05_pct']['dev27_macro']:.1f} & 87.9 & 39.8 & 86.5\\\\",
        f"\\ours{{}}, 16\\KiB{{}} (36 cols/scale) & 15.8 & {means['s14_lasq_16k']['aupro_05_pct']['dev27_macro']:.1f} & 86.2 & 34.8 & 85.3\\\\",
        f"\\oursRTN{{}}, 16\\KiB{{}} (peak RTN) & 15.8 & {means['s14_rtn4_peak_16k']['aupro_05_pct']['dev27_macro']:.1f} & 85.3 & 34.0 & 84.9\\\\",
        "```",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT_DIR).as_posix())
    print(f"Saved {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1024:.1f} KiB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--worker-dataset", type=str, default="")
    ap.add_argument("--gpu-id", type=int, default=-1)
    ap.add_argument("--repo-dir", type=str, default="", help="Optional local checkout of lasq-ad")
    args = ap.parse_args()

    ensure_deps_and_repo(Path(args.repo_dir) if args.repo_dir else None)
    from lasq_ad.features import load_dinov2_encoder
    from experiments.datasets.mvtec_visa import find_mvtec_root, find_visa_root

    if args.worker_dataset:
        run_worker(
            [args.worker_dataset], args.gpu_id,
            smoke_test=args.smoke_test, batch_size=args.batch_size,
            workers=args.workers, no_resume=args.no_resume,
        )
        return

    t_start = perf_counter()
    ensure_datasets(find_mvtec_root, find_visa_root, ["mvtec_ad", "visa"])
    prewarm_dinov2_s(load_dinov2_encoder)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus >= 2:
        print("Launching PARALLEL T4 x2 workers (MVTec AD on GPU 0, VisA on GPU 1) ...", flush=True)
        base_cmd = [sys.executable, __file__, "--batch-size", str(args.batch_size), "--workers", str(args.workers)]
        if args.smoke_test:
            base_cmd.append("--smoke-test")
        if args.no_resume:
            base_cmd.append("--no-resume")
        if args.repo_dir:
            base_cmd.extend(["--repo-dir", args.repo_dir])
        p0 = subprocess.Popen(base_cmd + ["--worker-dataset", "mvtec_ad", "--gpu-id", "0"])
        p1 = subprocess.Popen(base_cmd + ["--worker-dataset", "visa", "--gpu-id", "1"])
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Parallel worker failed: rc0={rc0}, rc1={rc1}")
    else:
        run_worker(
            ["mvtec_ad", "visa"], 0 if n_gpus >= 1 else -1,
            smoke_test=args.smoke_test, batch_size=args.batch_size,
            workers=args.workers, no_resume=args.no_resume,
        )

    all_rows: list[dict] = []
    for ckpt in sorted((OUT_DIR / "checkpoints").rglob("*.json")):
        all_rows.extend(json.loads(ckpt.read_text(encoding="utf-8"))["rows"])
    aggregate_and_write(all_rows, elapsed_min=(perf_counter() - t_start) / 60.0, smoke_test=args.smoke_test)
    print("\n" + (OUT_DIR / "summary.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
