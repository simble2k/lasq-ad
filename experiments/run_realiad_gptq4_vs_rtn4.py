"""
Kaggle GPU T4 x2 (auto-parallel) / T4 x1 script for Tier 3 Blind Real-IAD Ablation (M2):
  Comp-LDCT-GPTQ4 vs. Comp-LDCT-RTN4 vs. Same-Column FP32 Oracle at 64 KiB and 16 KiB
  across all 30 Real-IAD classes (5 camera views pooled per class, single bank per class).

Exact main Real-IAD pipeline parity:
  - DINOv2-B/14 with registers (blocks 5..8, FP16, 392+784 px, batch_size=8)
  - Streaming float64 covariance/PCA (`OnlineCovAccumulator`) on train -> minimal disk/RAM
  - Multi-bank chunked test scoring (`chunk_size=256`, `out_size=(224, 224)`) -> smooth + fuse
    + top-1% image score at 224x224, storing fp16 maps on CPU (~2.3 GB RAM for 6 arms)
  - Block-streaming GPU evaluator (`block = 1 << 24`, batch-64 bilinear 224 -> 256 upsample)
    matching `benchmark/harness/evaluate.py` without OOM (<4 GB VRAM on 15 GB T4!)
  - Per-class HuggingFace streaming (`Real-IAD/Real-IAD`, `realiad_1024/{cat}.zip`) with
    immediate cleanup after each class so `/tmp` stays <4 GB.

6 arms evaluated in ONE single DINOv2-B forward pass per class:
  1. lasq_gptq4_64k  : Comp-LDCT-GPTQ4 @ 64 KiB (parity check vs 89.16% AUP@5 / 40.28% AP / 87.59% I-AUC)
  2. ldct_rtn4_64k   : Comp-LDCT-RTN4  @ 64 KiB (the missing Table 3 ablation!)
  3. oracle_fp32_64k : Same-column FP32 oracle matching 64 KiB m_s
  4. lasq_gptq4_16k  : Comp-LDCT-GPTQ4 @ 16 KiB
  5. ldct_rtn4_16k   : Comp-LDCT-RTN4  @ 16 KiB (tight-budget GPTQ test on blind Real-IAD)
  6. oracle_fp32_16k : Same-column FP32 oracle matching 16 KiB m_s

Requirements on Kaggle:
  - Accelerator: GPU T4 x2 (auto-splits 15 classes on GPU 0 + 15 on GPU 1, ~2.0-2.8 hours)
                 or GPU T4 x1 (~3.8-5.0 hours)
  - Internet: ON
  - HF_TOKEN in Kaggle Secrets (Add-ons -> Secrets -> HF_TOKEN) with accepted access to
    https://huggingface.co/datasets/Real-IAD/Real-IAD (or mount Real-IAD in /kaggle/input)

Outputs `/kaggle/working/tier3_realiad_rtn4_gptq4.zip`:
  - `per_class.csv` (30 classes x 6 arms = 180 rows)
  - `summary.json` (30-class means, 64k parity check, paired Wilcoxon/Holm/Bootstrap 95% CI)
  - `summary.md` (ready-to-paste Markdown + Table 3 LaTeX rows)
  - `checkpoints/{category}.json` (atomic per-class resume)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter
from typing import Any
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

REPO_URLS = (
    "https://github.com/simble2k/lasq-ad.git",
)
REPO_DIR = Path("/tmp/lasq-ad")
WORK_TMP = Path("/tmp/sc203_realiad_tier3_tmp")
IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("/content")
OUT_DIR = WORK_ROOT / "tier3_realiad_rtn4_gptq4"
OUT_ZIP = WORK_ROOT / "tier3_realiad_rtn4_gptq4.zip"

HF_TOKEN_OVERRIDE = ""  # Optional fallback if not using Kaggle Secrets

# (arm_name, recipe_or_oracle, budget_kib)
ARMS: tuple[tuple[str, str, float], ...] = (
    ("lasq_gptq4_64k",  "Comp-LDCT-GPTQ4", 64.0),
    ("ldct_rtn4_64k",   "Comp-LDCT-RTN4",  64.0),
    ("oracle_fp32_64k", "FP32_ORACLE",     64.0),
    ("lasq_gptq4_16k",  "Comp-LDCT-GPTQ4", 16.0),
    ("ldct_rtn4_16k",   "Comp-LDCT-RTN4",  16.0),
    ("oracle_fp32_16k", "FP32_ORACLE",     16.0),
)

EXPECTED_64K_PARITY = {"aupro_05_pct": 89.16, "pixel_ap_pct": 40.28, "image_auroc_pct": 87.59}

CSV_COLS = [
    "cls", "arm", "budget_kib", "kib",
    "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct",
    "cols_392", "cols_784", "sides", "build_energy_ratio",
    "n_train", "n_test", "n_anom_without_mask",
]


# ==============================================================================
# Helpers: Token, Repo, Local Real-IAD Discovery
# ==============================================================================
def get_hf_token() -> str | None:
    if HF_TOKEN_OVERRIDE.strip():
        return HF_TOKEN_OVERRIDE.strip()
    for env_k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if os.environ.get(env_k):
            return os.environ[env_k]
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    return None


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


def find_realiad_local() -> Path | None:
    if not INPUT_ROOT.is_dir():
        return None
    skip = {"train", "test", "ground_truth", "images", "masks", "ok", "ng"}
    q = [(INPUT_ROOT, 0)]
    while q:
        cur, d = q.pop(0)
        if (cur / "realiad_jsons").is_dir() or (cur / "realiad_1024").is_dir():
            return cur
        if d < 4:
            try:
                for ch in sorted(cur.iterdir()):
                    if ch.is_dir() and ch.name.lower() not in skip:
                        q.append((ch, d + 1))
            except OSError:
                pass
    return None


def prewarm_dinov2(load_dinov2_encoder) -> None:
    print("Pre-warming DINOv2-B/14-reg4 weights on CPU ...", flush=True)
    enc = load_dinov2_encoder(arch="b14", device=torch.device("cpu"), max_block=8)
    del enc
    gc.collect()


# ==============================================================================
# Memory-Safe Block-Streaming Real-IAD Evaluator (Exact port of benchmark/harness/evaluate.py)
# ==============================================================================
_AUPRO_CAPS = (0.05, 0.10, 0.30)


@torch.no_grad()
def _pixel_metrics_block_streaming(
    masks: np.ndarray,
    maps: torch.Tensor,
    device: torch.device,
    *,
    block: int = 1 << 24,
) -> dict[str, Any]:
    """Exact block-streaming pixel AUROC, Pixel AP, and AUPRO@5/10/30% on GPU (<4 GB VRAM,
    ~0 extra CPU RAM, bit-exact match with `benchmark/harness/evaluate.py`)."""
    from lasq_ad.metrics import ExtendedLocalization

    ev = ExtendedLocalization(masks)
    s = maps.to(device, torch.float32).reshape(-1)
    if not torch.isfinite(s).all():
        raise ValueError("Non-finite anomaly maps")
    s, order = torch.sort(s, descending=True)
    reg = torch.empty(len(s), dtype=torch.int32, device=device)
    ids = torch.as_tensor(ev.region_ids, device=device)
    for i in range(0, len(s), block):
        reg[i : i + block] = ids[order[i : i + block]]
    del order, ids
    w = torch.as_tensor(ev.weights, device=device)
    n, nneg = len(s), ev.background_count
    npos = n - nneg
    tp0 = fp0 = 0.0
    ov0 = torch.zeros(3, dtype=torch.float64, device=device)
    run_tp = 0.0
    run_ov = torch.zeros((3, 1), dtype=torch.float64, device=device)
    auroc = ap = 0.0
    area = torch.zeros((len(_AUPRO_CAPS), 3), dtype=torch.float64, device=device)

    for a in range(0, n, block):
        b = min(a + block, n)
        r = reg[a:b].long()
        ctp = run_tp + (r > 0).double().cumsum(0)
        run_tp = float(ctp[-1])
        last = torch.ones(b - a, dtype=torch.bool, device=device)
        last[:-1] = s[a + 1 : b] != s[a : b - 1]
        if b < n:
            last[-1] = bool(s[b] != s[b - 1])
        e = last.nonzero().flatten()
        need_pro = (fp0 / nneg) <= _AUPRO_CAPS[-1]
        if need_pro:
            cov = run_ov + w[:, r].cumsum(1)
            run_ov = cov[:, -1:].clone()
            cov = cov[:, e]
        if not len(e):
            continue
        tp = ctp[e]
        cnt = (e + a + 1).double()
        fp = cnt - tp
        ptp = torch.cat((tp.new_tensor([tp0]), tp[:-1]))
        pfp = torch.cat((fp.new_tensor([fp0]), fp[:-1]))
        auroc += float(((fp - pfp) * (tp + ptp)).sum()) / 2.0
        ap += float(((tp - ptp) * tp / cnt).sum())
        if need_pro:
            x1, x0 = fp / nneg, pfp / nneg
            y1 = cov
            y0 = torch.cat((ov0[:, None], cov[:, :-1]), 1)
            for k_idx, cap in enumerate(_AUPRO_CAPS):
                full = x1 <= cap
                area[k_idx] += ((x1 - x0) * (y1 + y0))[:, full].sum(1) / 2.0
                cut = (~full & (x0 <= cap)).nonzero().flatten()
                if len(cut):
                    j = cut[0]
                    d = cap - x0[j]
                    ye = y0[:, j] + (y1[:, j] - y0[:, j]) * d / (x1[j] - x0[j])
                    area[k_idx] += d * (y0[:, j] + ye) / 2.0
            ov0 = cov[:, -1].clone()
        tp0, fp0 = float(tp[-1]), float(fp[-1])

    out: dict[str, Any] = {
        "pixel_auroc": auroc / npos / nneg,
        "pixel_ap": ap / npos,
    }
    for k_idx, (cap, tag) in enumerate(zip(_AUPRO_CAPS, ("05", "10", "30"))):
        v = (area[k_idx] / cap).tolist()
        out[f"aupro_{tag}"] = v[0]
    return out


def evaluate_streaming_realiad(
    labels: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    maps_cpu_f16: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Exact Real-IAD evaluation matching `benchmark/harness/evaluate.py` without GPU/CPU OOM.

    - Bilinearly upsamples 224x224 fp16 maps to masks' 256x256 in chunks of 64.
    - Image AUROC uses all test images via `lasq_ad.metrics.binary_auroc_and_ap(labels, scores)`.
    - Pixel metrics exclude anomalous images with empty GT masks (`ok` filter).
    - Returns values in [0, 1] (multiply by 100 for %).
    """
    from lasq_ad.metrics import binary_auroc_and_ap

    size = int(masks.shape[-1])
    maps_eval = maps_cpu_f16
    if int(maps_eval.shape[-1]) != size:
        with torch.no_grad():
            maps_eval = torch.cat([
                F.interpolate(
                    m[:, None].to(device=device, dtype=torch.float32),
                    size=(size, size),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0].cpu()
                for m in maps_eval.split(64)
            ], dim=0)

    scores_f64 = np.asarray(scores, dtype=np.float64).ravel()
    labels_arr = np.asarray(labels).ravel()
    img_auroc, _ = binary_auroc_and_ap(labels_arr, scores_f64)

    has_mask = masks.reshape(len(masks), -1).any(axis=1)
    ok = ~((labels_arr == 1) & (~has_mask))
    n_dropped = int((~ok).sum())

    if ok.all():
        px = _pixel_metrics_block_streaming(masks, maps_eval, device)
    else:
        px = _pixel_metrics_block_streaming(masks[ok], maps_eval[torch.as_tensor(ok)], device)

    return {
        "image_auroc": float(img_auroc),
        "pixel_auroc": float(px["pixel_auroc"]),
        "pixel_ap": float(px["pixel_ap"]),
        "aupro_05": float(px["aupro_05"]),
        "aupro_30": float(px["aupro_30"]),
        "n_anom_without_mask": n_dropped,
    }


# ==============================================================================
# Streaming Feature Extraction & Multi-Bank Scoring (Exact DINOv2-B Parity)
# ==============================================================================
@torch.no_grad()
def fit_streaming_spectra_and_covs(
    train_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
) -> tuple[list, list[torch.Tensor]]:
    from experiments.streaming_pca import OnlineCovAccumulator
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches

    accs: list[OnlineCovAccumulator | None] = [None, None]
    for b392, b784 in _iter_batches(train_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392 = encoder.forward_intermediates(
            b392.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        tok392 = (sum(t[0].float() for t in lv392) / float(len(BLOCKS))).half()
        if accs[0] is None:
            accs[0] = OnlineCovAccumulator(int(tok392.shape[-1]), device=device)
        accs[0].update(tok392)

        lv784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        tok784 = (sum(t.float() for t in lv784) / float(len(BLOCKS))).half()
        if accs[1] is None:
            accs[1] = OnlineCovAccumulator(int(tok784.shape[-1]), device=device)
        accs[1].update(tok784)

    spectra, covs = [], []
    for acc in accs:
        assert acc is not None
        sp, cov = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        covs.append(cov)
    return spectra, covs


def build_fp32_oracle_bank(
    spectra: list,
    cols_per_scale: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """Unquantized same-column FP32 oracle matching exact m_s complement columns."""
    heads = []
    for sp, m_s in zip(spectra, cols_per_scale):
        d = int(sp.dim)
        u_true = sp.evecs[:, d - m_s : d].detach().cpu().float().to(device).contiguous()
        mu_f32 = sp.mu.detach().cpu().to(torch.float16).float().to(device)
        heads.append({"mu": mu_f32, "Q": u_true, "side": "minor", "dim": d, "m": m_s, "codec": "fp32"})
    return {"header": {"sw": [0.4, 0.6]}, "heads": heads}


def compute_normal_energy_ratio(
    loaded_bank: dict[str, Any],
    spectra: list,
    covs_f64: list[torch.Tensor],
) -> float:
    ratios = []
    for head, sp, cov_f64 in zip(loaded_bank["heads"], spectra, covs_f64):
        d, m_s = int(head["dim"]), int(head["m"])
        c_d = 0.5 * (cov_f64.detach().cpu().double() + cov_f64.detach().cpu().double().T)
        u_true = sp.evecs[:, d - m_s : d].detach().cpu().double()
        q_d = head["Q"].detach().cpu().double()
        exact_e = float(torch.trace(u_true.T @ c_d @ u_true).item())
        post_e = float(torch.trace(q_d.T @ c_d @ q_d).item())
        ratios.append(post_e / max(exact_e, 1e-12))
    return round(float(np.mean(ratios)), 4)


@torch.no_grad()
def score_realiad_test_multi_banks(
    test_paths: list[Path],
    encoder: torch.nn.Module,
    banks: dict[str, dict],
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
    chunk_size: int = 256,
) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor]]:
    """Single-pass DINOv2-B extraction in chunks of 256 images -> score all 6 banks at 224x224
    (exact main Real-IAD protocol), storing fp16 maps on CPU to keep RAM <2.5 GB."""
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches
    from lasq_ad.scoring import score_multiscale_bank

    n_test = len(test_paths)
    scores_out = {k: np.empty(n_test, dtype=np.float32) for k in banks}
    maps_out = {k: torch.empty((n_test, 224, 224), dtype=torch.float16) for k in banks}

    for start in range(0, n_test, chunk_size):
        chunk = test_paths[start : start + chunk_size]
        end = start + len(chunk)
        t392_l, t784_l = [], []
        for b392, b784 in _iter_batches(chunk, "full-frame", batch_size, sizes=SIZES, workers=workers):
            lv392 = encoder.forward_intermediates(
                b392.to(device=device, dtype=torch.float16, non_blocking=True),
                indices=list(BLOCKS), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
            )
            t392_l.append((sum(t[0].float() for t in lv392) / float(len(BLOCKS))).half().cpu())

            lv784 = encoder.forward_intermediates(
                b784.to(device=device, dtype=torch.float16, non_blocking=True),
                indices=list(BLOCKS), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True,
            )
            t784_l.append((sum(t.float() for t in lv784) / float(len(BLOCKS))).half().cpu())

        toks = [torch.cat(t392_l, dim=0), torch.cat(t784_l, dim=0)]
        for k, bank in banks.items():
            s, m = score_multiscale_bank(toks, bank, device, out_size=(224, 224), batch_size=32)
            scores_out[k][start:end] = s.float().cpu().numpy()
            maps_out[k][start:end] = m.to(dtype=torch.float16, device="cpu")
        del toks, t392_l, t784_l

    return scores_out, maps_out


# ==============================================================================
# Paired Statistical Tests (Bootstrap 95% CI + Wilcoxon + Holm)
# ==============================================================================
def paired_stats_family(
    diffs_by_name: dict[str, np.ndarray],
    *,
    margin_pp: float = 0.5,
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
            verdict = "better" if out[k]["delta_pp"] > 0 else "worse"
        else:
            verdict = "inconclusive"
        out[k]["verdict"] = verdict
    return out


# ==============================================================================
# Worker Loop
# ==============================================================================
def run_worker(
    categories: list[str],
    gpu_id: int,
    *,
    batch_size: int,
    workers: int,
    chunk_size: int,
    no_resume: bool,
) -> list[dict]:
    from lasq_ad.bank import encode_bank, load_bank
    from lasq_ad.features import load_dinov2_encoder
    from experiments.datasets.realiad import (
        cleanup_realiad_category,
        ensure_realiad_jsons,
        load_realiad_category,
        prepare_realiad_category_images,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    worker_tmp = WORK_TMP / f"gpu{max(gpu_id, 0)}"
    worker_tmp.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available() and gpu_id >= 0:
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    tag = f"[GPU{gpu_id if gpu_id >= 0 else 0}]"
    local_root = find_realiad_local()
    hf_token = get_hf_token()
    jsons_dir = ensure_realiad_jsons(WORK_TMP / "shared_jsons", local_root=local_root, hf_token=hf_token)
    encoder = load_dinov2_encoder(arch="b14", device=device, max_block=8)

    collected: list[dict] = []
    for idx, cat in enumerate(categories, 1):
        ckpt = OUT_DIR / "checkpoints" / f"{cat}.json"
        if ckpt.is_file() and not no_resume:
            saved = json.loads(ckpt.read_text(encoding="utf-8"))
            collected.extend(saved["rows"])
            print(f"{tag} [{idx}/{len(categories)}] {cat}: resumed", flush=True)
            continue

        t0 = perf_counter()
        cat_img_dir, should_cleanup = prepare_realiad_category_images(
            cat, worker_tmp, local_root=local_root, hf_token=hf_token
        )
        try:
            split = load_realiad_category(cat_img_dir, jsons_dir, cat, mask_size=(256, 256))
            print(
                f"{tag} [{idx}/{len(categories)}] {cat}: train={len(split.train_paths)}, "
                f"test={len(split.test_paths)} ...",
                flush=True,
            )

            # 1. Single streaming pass on train images
            spectra, covs_f64 = fit_streaming_spectra_and_covs(
                split.train_paths, encoder, device, batch_size=batch_size, workers=workers
            )

            # 2. Encode all 6 banks
            banks: dict[str, dict] = {}
            arm_meta: dict[str, dict] = {}
            cols_by_budget: dict[float, list[int]] = {}

            for arm, recipe, budget_kib in ARMS:
                if recipe == "FP32_ORACLE":
                    cols_s = cols_by_budget[budget_kib]
                    bank = build_fp32_oracle_bank(spectra, cols_s, device)
                    kib_val = round(sum(2 * int(sp.dim) + 4 * int(sp.dim) * m for sp, m in zip(spectra, cols_s)) / 1024.0, 2)
                    arm_meta[arm] = {
                        "kib": kib_val,
                        "cols_392": cols_s[0],
                        "cols_784": cols_s[1],
                        "sides": "minor+minor",
                        "ratio": 1.0,
                    }
                    banks[arm] = bank
                else:
                    enc = encode_bank(spectra, recipe, budget_kib=budget_kib, covs=covs_f64)
                    bank = load_bank(enc["payload"], device=device, compute_diagnostics=False)
                    cols_by_budget[budget_kib] = list(enc["cols_per_scale"])
                    arm_meta[arm] = {
                        "kib": round(enc["raw_bytes"] / 1024.0, 2),
                        "cols_392": int(enc["cols_per_scale"][0]),
                        "cols_784": int(enc["cols_per_scale"][1]),
                        "sides": "+".join(enc["sides_per_scale"]),
                        "ratio": compute_normal_energy_ratio(bank, spectra, covs_f64),
                    }
                    banks[arm] = bank

            # 3. Single chunked forward pass over test images scoring all 6 banks at 224x224
            scores_by_arm, maps_by_arm = score_realiad_test_multi_banks(
                split.test_paths, encoder, banks, device,
                batch_size=batch_size, workers=workers, chunk_size=chunk_size,
            )

            # 4. Evaluate each arm with memory-safe block-streaming evaluator
            cat_rows: list[dict] = []
            for arm, _, budget_kib in ARMS:
                ev = evaluate_streaming_realiad(
                    split.labels, split.masks, scores_by_arm[arm], maps_by_arm[arm], device=device
                )
                maps_by_arm[arm] = None  # free CPU map buffer immediately
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                m = arm_meta[arm]
                cat_rows.append({
                    "cls": cat,
                    "arm": arm,
                    "budget_kib": budget_kib,
                    "kib": m["kib"],
                    "aupro_05_pct": round(100.0 * ev["aupro_05"], 4),
                    "aupro_30_pct": round(100.0 * ev["aupro_30"], 4),
                    "pixel_ap_pct": round(100.0 * ev["pixel_ap"], 4),
                    "image_auroc_pct": round(100.0 * ev["image_auroc"], 4),
                    "cols_392": m["cols_392"],
                    "cols_784": m["cols_784"],
                    "sides": m["sides"],
                    "build_energy_ratio": m["ratio"],
                    "n_train": len(split.train_paths),
                    "n_test": len(split.test_paths),
                    "n_anom_without_mask": ev["n_anom_without_mask"],
                })

            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = ckpt.with_suffix(".json.tmp")
            tmp_ckpt.write_text(json.dumps({
                "category": cat,
                "elapsed_s": round(perf_counter() - t0, 2),
                "rows": cat_rows,
            }, indent=2), encoding="utf-8")
            os.replace(tmp_ckpt, ckpt)
            collected.extend(cat_rows)

            r_map = {r["arm"]: r for r in cat_rows}
            print(
                f"{tag}   done {cat} in {(perf_counter() - t0)/60.0:.1f}m | "
                f"64k GPTQ={r_map['lasq_gptq4_64k']['aupro_05_pct']:.2f} vs RTN={r_map['ldct_rtn4_64k']['aupro_05_pct']:.2f} | "
                f"16k GPTQ={r_map['lasq_gptq4_16k']['aupro_05_pct']:.2f} vs RTN={r_map['ldct_rtn4_16k']['aupro_05_pct']:.2f}",
                flush=True,
            )
            del split, spectra, covs_f64, banks, scores_by_arm, maps_by_arm
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            if should_cleanup:
                cleanup_realiad_category(worker_tmp, cat)

    return collected


def build_outputs(categories: list[str], *, smoke_test: bool, elapsed_min: float, mode: str) -> None:
    all_rows, missing = [], []
    for cat in categories:
        ckpt = OUT_DIR / "checkpoints" / f"{cat}.json"
        if not ckpt.is_file():
            missing.append(cat)
            continue
        all_rows.extend(json.loads(ckpt.read_text(encoding="utf-8"))["rows"])
    if missing:
        raise RuntimeError(f"Missing checkpoints for Real-IAD classes: {missing}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus else ["cpu"]

    summary: dict[str, Any] = {
        "smoke_test": bool(smoke_test),
        "n_classes": len(categories),
        "mode": mode,
        "elapsed_min": round(elapsed_min, 2),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "gpus": gpu_names},
        "means": {},
    }

    for arm, _, _ in ARMS:
        sub = [r for r in all_rows if r["arm"] == arm]
        if not sub:
            continue
        summary["means"][arm] = {
            k: round(float(np.mean([float(r[k]) for r in sub])), 4)
            for k in ("kib", "aupro_05_pct", "aupro_30_pct", "pixel_ap_pct", "image_auroc_pct", "build_energy_ratio")
        }

    if len(categories) == 30 and "lasq_gptq4_64k" in summary["means"]:
        obs = summary["means"]["lasq_gptq4_64k"]
        summary["parity_check_64k"] = {
            k: {"observed": obs[k], "expected": v, "delta_pp": round(obs[k] - v, 4)}
            for k, v in EXPECTED_64K_PARITY.items()
        }

    if len(categories) >= 5:
        by_arm = {arm: {r["cls"]: float(r["aupro_05_pct"]) for r in all_rows if r["arm"] == arm} for arm, _, _ in ARMS}
        diffs = {
            "64k_gptq_minus_rtn":    np.array([by_arm["lasq_gptq4_64k"][c] - by_arm["ldct_rtn4_64k"][c]   for c in categories]),
            "64k_gptq_minus_oracle": np.array([by_arm["lasq_gptq4_64k"][c] - by_arm["oracle_fp32_64k"][c] for c in categories]),
            "16k_gptq_minus_rtn":    np.array([by_arm["lasq_gptq4_16k"][c] - by_arm["ldct_rtn4_16k"][c]   for c in categories]),
            "16k_gptq_minus_oracle": np.array([by_arm["lasq_gptq4_16k"][c] - by_arm["oracle_fp32_16k"][c] for c in categories]),
        }
        summary["paired_stats"] = paired_stats_family(diffs)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        f"# Tier 3 Real-IAD ({len(categories)} classes): GPTQ4 vs. RTN4 vs. FP32 Oracle @ 64 & 16 KiB",
        "",
        f"- Mode: `{mode}` | Elapsed: `{summary['elapsed_min']} min` | GPUs: `{gpu_names}`",
        "",
        "| Arm | KiB | **AUP@5** | AUP@30 | Pix.AP | I-AUC | Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, _, _ in ARMS:
        if arm not in summary["means"]:
            continue
        e = summary["means"][arm]
        md.append(
            f"| `{arm}` | {e['kib']:.1f} | **{e['aupro_05_pct']:.2f}** | "
            f"{e['aupro_30_pct']:.2f} | {e['pixel_ap_pct']:.2f} | "
            f"{e['image_auroc_pct']:.2f} | {e['build_energy_ratio']:.2f}x |"
        )
    if "paired_stats" in summary:
        md += ["", "## Paired Wilcoxon + Holm (across 4 contrasts)", "| Contrast | $\\Delta$ (pp) | 95% CI | Won | Holm $p$ | Verdict |", "|---|---:|---|---:|---:|---|"]
        for k, st in summary["paired_stats"].items():
            md.append(
                f"| `{k}` | {st['delta_pp']:+.2f} | [{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}] | "
                f"{st['won']}/{st['total']} | {st['p_holm']:.4f} | {st['verdict']} |"
            )

    md_text = "\n".join(md) + "\n"
    (OUT_DIR / "summary.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)

    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(OUT_DIR)))
    print(f"DONE! Saved {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1024:.1f} KiB)", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tier 3 Real-IAD: Comp-LDCT-GPTQ4 vs RTN4 @ 64 & 16 KiB.")
    ap.add_argument("--categories", type=str, default="", help="Comma-separated subset (default: all 30)")
    ap.add_argument("--shard", type=str, default="", help="Optional shard k/n, e.g. 0/2 or 1/2")
    ap.add_argument("--gpu", type=int, default=-1)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="Run eraser only (~4 min)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--repo-dir", type=str, default="", help="Optional local checkout of lasq-ad")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t_start = perf_counter()
    ensure_deps_and_repo(Path(args.repo_dir) if args.repo_dir else None)

    from experiments.datasets.realiad import REALIAD_CATEGORIES, ensure_realiad_jsons
    from lasq_ad.features import load_dinov2_encoder

    if args.smoke_test:
        cats = ["eraser"]
    elif args.categories.strip():
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    else:
        cats = list(REALIAD_CATEGORIES)

    if args.shard.strip():
        k_str, n_str = args.shard.split("/")
        k_idx, n_sh = int(k_str), int(n_str)
        cats = [c for i, c in enumerate(cats) if i % n_sh == k_idx]

    if args.worker:
        run_worker(
            cats, args.gpu,
            batch_size=args.batch_size, workers=args.workers,
            chunk_size=args.chunk_size, no_resume=args.no_resume,
        )
        return 0

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    local_root = find_realiad_local()
    hf_token = get_hf_token()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token  # propagate to T4 x2 child subprocesses
    # Pre-download shared JSONs & DINOv2 weights before spawning workers
    ensure_realiad_jsons(WORK_TMP / "shared_jsons", local_root=local_root, hf_token=hf_token)

    if n_gpus >= 2 and len(cats) >= 2:
        mode = f"parallel_t4x2 ({n_gpus} GPUs, {len(cats)} classes)"
        prewarm_dinov2(load_dinov2_encoder)
        cats_g0 = cats[0::2]
        cats_g1 = cats[1::2]
        base_cmd = [
            sys.executable, str(Path(__file__).resolve()), "--worker",
            "--batch-size", str(args.batch_size),
            "--workers", str(args.workers),
            "--chunk-size", str(args.chunk_size),
        ]
        if args.no_resume:
            base_cmd.append("--no-resume")
        if args.repo_dir:
            base_cmd.extend(["--repo-dir", args.repo_dir])
        p0 = subprocess.Popen(base_cmd + ["--gpu", "0", "--categories", ",".join(cats_g0)])
        p1 = subprocess.Popen(base_cmd + ["--gpu", "1", "--categories", ",".join(cats_g1)])
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Worker failed: gpu0={rc0}, gpu1={rc1}")
    else:
        mode = "sequential_single_gpu" if n_gpus == 1 else "sequential_cpu"
        run_worker(
            cats, 0 if n_gpus == 1 else -1,
            batch_size=args.batch_size, workers=args.workers,
            chunk_size=args.chunk_size, no_resume=args.no_resume,
        )

    build_outputs(cats, smoke_test=args.smoke_test, elapsed_min=(perf_counter() - t_start) / 60.0, mode=mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
