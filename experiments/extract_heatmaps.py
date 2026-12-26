"""Extract qualitative 256x256 anomaly heatmaps for selected MVTec AD, VisA, and Real-IAD classes.

Uses the unified 100%-train full-frame protocol (DINOv2-B/14-reg4 blocks 5-8 at 392+784 px,
streaming float64 covariance via Chan's online formula, and 256x256 anomaly maps) to produce
lightweight .npz/.json bundles under ``assets/heatmaps/bundles/`` for CPU rendering.

Examples:
    python experiments/extract_heatmaps.py --dataset mvtec_ad
    python experiments/extract_heatmaps.py --dataset visa
    python experiments/extract_heatmaps.py --dataset realiad --max-test-samples 120
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lasq_ad.bank import encode_bank, load_bank  # noqa: E402
from lasq_ad.features import BLOCKS, SIZES, _iter_batches, load_dinov2_encoder  # noqa: E402
from lasq_ad.metrics import ExtendedLocalization, binary_auroc_and_ap  # noqa: E402
from lasq_ad.scoring import score_images  # noqa: E402

from experiments.datasets.mvtec_visa import (  # noqa: E402
    ClassSplit,
    find_mvtec_root,
    find_visa_root,
    load_mvtec_category,
    load_visa_category,
    resize_mask_full_frame,
)
from experiments.datasets.realiad import (  # noqa: E402
    _find_json_file,
    _resolve_entry_path,
    cleanup_realiad_category,
    ensure_realiad_jsons,
    prepare_realiad_category_images,
)
from experiments.streaming_pca import OnlineCovAccumulator  # noqa: E402

DEFAULT_CATEGORIES: dict[str, list[str]] = {
    "mvtec_ad": ["leather", "carpet", "pill", "transistor"],
    "visa": ["cashew", "capsules", "macaroni1"],
    "realiad": ["eraser", "bottle_cap", "tape", "toothbrush"],
}

DEFAULT_MODES: dict[str, dict[str, str]] = {
    "mvtec_ad": {"transistor": "worst"},
    "visa": {},
    "realiad": {"toothbrush": "worst"},
}

DEFAULT_SEARCH_ROOTS: tuple[Path, ...] = (
    REPO_ROOT / "datasets",
    REPO_ROOT.parent / "sc203_datasets",
    Path("/content/datasets"),
    Path("/content"),
)


@dataclass(frozen=True)
class RankedSample:
    """Localization scores and metadata for one anomalous test image."""

    index: int
    rel_path: str
    defect_type: str
    score_fp16: float
    score_gptq4: float
    aupro5_fp16: float
    aupro5_gptq4: float
    pixel_ap_fp16: float
    pixel_ap_gptq4: float
    defect_area_frac: float


def _parse_kv_pairs(items: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in items or ():
        if "=" not in raw:
            raise ValueError(f"Expected key=value override, got {raw!r}")
        k, v = raw.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _infer_defect_type(dataset: str, img_path: Path) -> str:
    if dataset == "mvtec_ad":
        return img_path.parent.name
    if dataset == "realiad":
        # Real-IAD stores defects under NG/<defect_code>/... or encodes defect code in filename
        parts = img_path.parts
        if "NG" in parts:
            idx = parts.index("NG")
            if idx + 1 < len(parts) - 1:
                return parts[idx + 1]
        return img_path.parent.name
    # VisA: anomaly/<defect_type> or test/<defect> or filename stem
    return img_path.parent.name


def _relative_display_path(img_path: Path, dataset: str, category: str) -> str:
    parts = list(img_path.parts)
    if category in parts:
        idx = parts.index(category)
        return "/".join(parts[idx:])
    return f"{dataset}/{category}/{img_path.parent.name}/{img_path.name}"


def _sample_stratified_indices(
    strata: list[str],
    max_samples: int,
    seed: int,
) -> list[int]:
    """Deterministic round-robin stratified subsample across defect types."""
    if max_samples <= 0 or len(strata) <= max_samples:
        return list(range(len(strata)))
    rng = np.random.default_rng(int(seed))
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, key in enumerate(strata):
        groups[key].append(idx)
    for key in groups:
        arr = np.asarray(groups[key], dtype=np.int64)
        rng.shuffle(arr)
        groups[key] = arr.tolist()

    selected: list[int] = []
    keys = sorted(groups.keys())
    pos = {k: 0 for k in keys}
    while len(selected) < max_samples:
        progressed = False
        for k in keys:
            if pos[k] < len(groups[k]):
                selected.append(groups[k][pos[k]])
                pos[k] += 1
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
    return sorted(selected)


def _load_realiad_split_fast(
    cat_img_dir: Path,
    jsons_dir: Path,
    category: str,
    *,
    max_test_samples: int = 120,
    seed: int = 203,
    mask_size: tuple[int, int] = (256, 256),
) -> tuple[ClassSplit, list[str]]:
    """Load all normal train paths and a fast stratified sample of anomalous test images with masks."""
    json_path = _find_json_file(jsons_dir, category)
    if json_path is None:
        raise FileNotFoundError(f"Real-IAD split JSON not found for {category!r} in {jsons_dir}")

    meta_doc = json.loads(json_path.read_text(encoding="utf-8"))
    meta = meta_doc.get("meta", {})
    prefix = str(meta.get("prefix", ""))
    normal_class = str(meta.get("normal_class", "OK"))

    train_paths: list[Path] = []
    for item in meta_doc.get("train", []):
        if str(item.get("anomaly_class", normal_class)) == normal_class:
            train_paths.append(_resolve_entry_path(cat_img_dir, str(item["image_path"]), prefix))

    anom_entries: list[dict] = []
    strata: list[str] = []
    for item in meta_doc.get("test", []):
        anom_cls = str(item.get("anomaly_class", normal_class))
        mask_rel = item.get("mask_path")
        if anom_cls != normal_class and mask_rel:
            anom_entries.append(item)
            strata.append(anom_cls)

    if not train_paths or not anom_entries:
        raise ValueError(f"Incomplete Real-IAD split for {category}: train={len(train_paths)}, anom={len(anom_entries)}")

    chosen_idx = _sample_stratified_indices(strata, max_test_samples, seed)
    test_paths: list[Path] = []
    masks: list[np.ndarray] = []
    defect_types: list[str] = []
    for idx in chosen_idx:
        item = anom_entries[idx]
        test_paths.append(_resolve_entry_path(cat_img_dir, str(item["image_path"]), prefix))
        mask_p = _resolve_entry_path(cat_img_dir, str(item["mask_path"]), prefix)
        masks.append(resize_mask_full_frame(mask_p, mask_size))
        defect_types.append(str(item.get("anomaly_class", "anomaly")))

    split = ClassSplit(
        dataset="realiad",
        category=category,
        train_paths=train_paths,
        test_paths=test_paths,
        labels=np.ones(len(test_paths), dtype=np.int64),
        masks=np.stack(masks, axis=0),
    )
    return split, defect_types


def _filter_anomalous_split(
    split: ClassSplit,
    *,
    max_test_samples: int,
    seed: int,
) -> tuple[ClassSplit, list[str]]:
    """Keep only anomalous test images with non-empty masks (optionally stratified-subsampled)."""
    anom_indices = [
        i for i in range(len(split.test_paths))
        if int(split.labels[i]) == 1 and bool(split.masks[i].any())
    ]
    if not anom_indices:
        raise ValueError(f"No anomalous test images with non-empty masks found for {split.dataset}/{split.category}")
    strata = [_infer_defect_type(split.dataset, split.test_paths[i]) for i in anom_indices]
    picked = _sample_stratified_indices(strata, max_test_samples, seed)
    final_idx = [anom_indices[p] for p in picked]
    filtered = ClassSplit(
        dataset=split.dataset,
        category=split.category,
        train_paths=split.train_paths,
        test_paths=[split.test_paths[i] for i in final_idx],
        labels=split.labels[final_idx],
        masks=split.masks[final_idx],
    )
    defect_types = [_infer_defect_type(split.dataset, p) for p in filtered.test_paths]
    return filtered, defect_types


def rank_anomalous_samples(
    masks: np.ndarray,
    maps_fp16: np.ndarray,
    maps_gptq4: np.ndarray,
    scores_fp16: np.ndarray,
    scores_gptq4: np.ndarray,
    rel_paths: Sequence[str],
    defect_types: Sequence[str],
) -> list[RankedSample]:
    """Compute exact per-image AUPRO@5 and Pixel AP for every anomalous candidate."""
    ranked: list[RankedSample] = []
    cpu = torch.device("cpu")
    for idx in range(len(rel_paths)):
        mask = masks[idx]
        if not mask.any() or mask.all():
            continue
        m_fp16 = maps_fp16[idx]
        m_gptq4 = maps_gptq4[idx]
        ev = ExtendedLocalization(mask[None, ...]).on_device(cpu)
        aupro_fp16 = float(ev.evaluate_device(torch.from_numpy(m_fp16[None, ...]).float())["aupro_05"]) * 100.0
        aupro_gptq4 = float(ev.evaluate_device(torch.from_numpy(m_gptq4[None, ...]).float())["aupro_05"]) * 100.0
        _, ap_fp16 = binary_auroc_and_ap(mask, m_fp16)
        _, ap_gptq4 = binary_auroc_and_ap(mask, m_gptq4)
        ranked.append(RankedSample(
            index=idx,
            rel_path=str(rel_paths[idx]),
            defect_type=str(defect_types[idx]),
            score_fp16=float(scores_fp16[idx]),
            score_gptq4=float(scores_gptq4[idx]),
            aupro5_fp16=aupro_fp16,
            aupro5_gptq4=aupro_gptq4,
            pixel_ap_fp16=float((ap_fp16 or 0.0) * 100.0),
            pixel_ap_gptq4=float((ap_gptq4 or 0.0) * 100.0),
            defect_area_frac=float(mask.mean()),
        ))
    if not ranked:
        raise ValueError("No valid anomalous images with both foreground and background pixels")
    return ranked


def select_ranked_sample(
    ranked: Sequence[RankedSample],
    *,
    mode: str = "best",
    override_substring: str | None = None,
) -> RankedSample:
    """Pick the best-localized, lowest-scoring, or explicitly overridden test sample."""
    if override_substring:
        matches = [r for r in ranked if override_substring in r.rel_path]
        if not matches:
            raise ValueError(f"Override {override_substring!r} matched none of {len(ranked)} ranked samples")
        return matches[0]

    if mode == "best":
        # Prefer visible defects (>= 0.15% pixels) with crisp AUPRO@5 and Pixel AP and tight FP16-vs-INT4 agreement
        visible = [r for r in ranked if r.defect_area_frac >= 0.0015] or list(ranked)
        return max(
            visible,
            key=lambda r: (
                r.aupro5_gptq4 + 0.5 * r.pixel_ap_gptq4 - 0.1 * abs(r.aupro5_gptq4 - r.aupro5_fp16),
                r.aupro5_gptq4,
                r.pixel_ap_gptq4,
            ),
        )
    if mode == "worst":
        visible = [r for r in ranked if r.defect_area_frac >= 0.002] or list(ranked)
        return min(
            visible,
            key=lambda r: (r.aupro5_gptq4 + 0.25 * r.pixel_ap_gptq4, r.aupro5_gptq4),
        )
    raise ValueError(f"Unsupported selection mode: {mode!r}")


@torch.no_grad()
def _fit_streaming_spectra_and_covs(
    train_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
) -> tuple[list, list[torch.Tensor]]:
    """Single-pass streaming float64 covariance & PCA over 392+784 full-frame train images."""
    accs: list[OnlineCovAccumulator | None] = [None, None]
    for b392, b784 in _iter_batches(train_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392_raw = encoder.forward_intermediates(
            b392.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        tok392 = (sum(t[0].float() for t in lv392_raw) / float(len(BLOCKS))).half()
        if accs[0] is None:
            accs[0] = OnlineCovAccumulator(int(tok392.shape[-1]), device=device)
        accs[0].update(tok392)

        lv784_raw = encoder.forward_intermediates(
            b784.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        tok784 = (sum(t.float() for t in lv784_raw) / float(len(BLOCKS))).half()
        if accs[1] is None:
            accs[1] = OnlineCovAccumulator(int(tok784.shape[-1]), device=device)
        accs[1].update(tok784)

    spectra, covs = [], []
    for acc in accs:
        if acc is None:
            raise RuntimeError("No training batches processed")
        sp, cov = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        covs.append(cov)
    return spectra, covs


@torch.no_grad()
def _score_test_paths(
    test_paths: list[Path],
    encoder: torch.nn.Module,
    bank_fp16: dict,
    bank_gptq4: dict,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
    chunk_size: int = 64,
    out_size: tuple[int, int] = (256, 256),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score test images in chunks to keep memory small and return float32 CPU arrays."""
    sc_fp16_all, sc_gptq4_all = [], []
    mp_fp16_all, mp_gptq4_all = [], []

    for start in range(0, len(test_paths), chunk_size):
        chunk_paths = test_paths[start : start + chunk_size]
        t392_list, t784_list = [], []
        for b392, b784 in _iter_batches(chunk_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
            lv392_raw = encoder.forward_intermediates(
                b392.to(device=device, dtype=torch.float16, non_blocking=True),
                indices=list(BLOCKS), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
            )
            t392_list.append((sum(t[0].float() for t in lv392_raw) / float(len(BLOCKS))).half().cpu())

            lv784_raw = encoder.forward_intermediates(
                b784.to(device=device, dtype=torch.float16, non_blocking=True),
                indices=list(BLOCKS), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True,
            )
            t784_list.append((sum(t.float() for t in lv784_raw) / float(len(BLOCKS))).half().cpu())

        toks = [torch.cat(t392_list, dim=0), torch.cat(t784_list, dim=0)]
        s_fp16, m_fp16 = score_images(toks, bank_fp16, device=device, out_size=out_size, batch_size=32)
        s_gptq, m_gptq = score_images(toks, bank_gptq4, device=device, out_size=out_size, batch_size=32)

        sc_fp16_all.append(s_fp16.float().cpu().numpy())
        sc_gptq4_all.append(s_gptq.float().cpu().numpy())
        mp_fp16_all.append(m_fp16.float().cpu().numpy())
        mp_gptq4_all.append(m_gptq.float().cpu().numpy())

    return (
        np.concatenate(sc_fp16_all, axis=0),
        np.concatenate(sc_gptq4_all, axis=0),
        np.concatenate(mp_fp16_all, axis=0),
        np.concatenate(mp_gptq4_all, axis=0),
    )


def compute_expected_normal_score(bank: dict, covs_f64: Sequence[torch.Tensor]) -> float:
    """Analytical expected normal patch score 0.4*E_392 + 0.6*E_784 = sum w_s * tr(Q_s^T Sigma_s Q_s)."""
    weights = bank["header"].get("sw", [0.4, 0.6] if len(bank["heads"]) == 2 else [1.0 / len(bank["heads"])] * len(bank["heads"]))
    total = 0.0
    for head, cov_cpu, w in zip(bank["heads"], covs_f64, weights, strict=True):
        cov_d = 0.5 * (cov_cpu.detach().cpu().double() + cov_cpu.detach().cpu().double().T)
        q_d = head["Q"].detach().cpu().double()
        if head["m"] == 0:
            e_scale = float(torch.trace(cov_d).item()) if head["side"] == "top" else 0.0
        else:
            e_proj = float(torch.trace(q_d.T @ cov_d @ q_d).item())
            e_scale = float(torch.trace(cov_d).item()) - e_proj if head["side"] == "top" else e_proj
        total += float(w) * max(e_scale, 1e-12)
    return max(total, 1e-12)


def _resize_rgb_full_frame(img_path: Path, size_hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize((int(size_hw[1]), int(size_hw[0])), Image.Resampling.BICUBIC)
        return np.asarray(rgb, dtype=np.uint8)


def _resolve_local_dataset_root(dataset: str, explicit_root: str | None) -> Path:
    if explicit_root:
        p = Path(explicit_root)
        if not p.is_dir():
            raise FileNotFoundError(f"Dataset root does not exist: {p}")
        return p
    if dataset == "mvtec_ad":
        found = find_mvtec_root(DEFAULT_SEARCH_ROOTS)
    elif dataset == "visa":
        found = find_visa_root(DEFAULT_SEARCH_ROOTS)
    else:
        raise ValueError(f"Unexpected dataset for local root lookup: {dataset}")
    if found is None:
        raise FileNotFoundError(f"Could not find {dataset} under {[str(r) for r in DEFAULT_SEARCH_ROOTS]}")
    return found


def save_bundle(out_bundle: Path, records: list[dict], candidates_by_cat: dict[str, list[dict]]) -> None:
    """Write lightweight compressed .npz bundle plus sidecar .json metadata."""
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_bundle,
        datasets=np.asarray([r["dataset"] for r in records]),
        categories=np.asarray([r["category"] for r in records]),
        selection_modes=np.asarray([r["selection_mode"] for r in records]),
        rel_paths=np.asarray([r["rel_path"] for r in records]),
        defect_types=np.asarray([r["defect_type"] for r in records]),
        rgb_256=np.stack([r["rgb_256"] for r in records], axis=0).astype(np.uint8),
        gt_masks=np.stack([r["gt_mask"] for r in records], axis=0).astype(bool),
        maps_fp16=np.stack([r["map_fp16"] for r in records], axis=0).astype(np.float32),
        maps_gptq4=np.stack([r["map_gptq4"] for r in records], axis=0).astype(np.float32),
        img_scores_fp16=np.asarray([r["img_score_fp16"] for r in records], dtype=np.float32),
        img_scores_gptq4=np.asarray([r["img_score_gptq4"] for r in records], dtype=np.float32),
        img_aupro5_fp16=np.asarray([r["img_aupro5_fp16"] for r in records], dtype=np.float32),
        img_aupro5_gptq4=np.asarray([r["img_aupro5_gptq4"] for r in records], dtype=np.float32),
        img_pixel_ap_fp16=np.asarray([r["img_pixel_ap_fp16"] for r in records], dtype=np.float32),
        img_pixel_ap_gptq4=np.asarray([r["img_pixel_ap_gptq4"] for r in records], dtype=np.float32),
        kib_fp16=np.asarray([r["kib_fp16"] for r in records], dtype=np.float32),
        kib_gptq4=np.asarray([r["kib_gptq4"] for r in records], dtype=np.float32),
        norm_baseline_fp16=np.asarray([r.get("norm_baseline_fp16", 1.0) for r in records], dtype=np.float32),
        norm_baseline_gptq4=np.asarray([r.get("norm_baseline_gptq4", 1.0) for r in records], dtype=np.float32),
    )
    meta_path = out_bundle.with_suffix(".json")
    meta_records = [
        {k: v for k, v in r.items() if k not in ("rgb_256", "gt_mask", "map_fp16", "map_gptq4")}
        for r in records
    ]
    meta_path.write_text(
        json.dumps({"records": meta_records, "candidates": candidates_by_cat}, indent=2),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract 256x256 full-frame heatmap bundles for selected classes.")
    ap.add_argument("--dataset", required=True, choices=["mvtec_ad", "visa", "realiad"])
    ap.add_argument("--categories", nargs="+", default=None)
    ap.add_argument("--selection-overrides", nargs="*", default=None, help="e.g. transistor=worst toothbrush=worst")
    ap.add_argument("--sample-overrides", nargs="*", default=None, help="e.g. leather=005.png")
    ap.add_argument("--max-test-samples", type=int, default=0, help="Stratified test cap (0 = all anomalous test images)")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--work-root", type=str, default=str(REPO_ROOT / ".tmp_realiad"))
    ap.add_argument("--hf-token", type=str, default=None)
    ap.add_argument("--keep-realiad-cache", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=203)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out-bundle", type=str, default=None)
    args = ap.parse_args(argv)

    categories = list(args.categories) if args.categories else list(DEFAULT_CATEGORIES[args.dataset])
    mode_map = dict(DEFAULT_MODES[args.dataset])
    mode_map.update(_parse_kv_pairs(args.selection_overrides))
    sample_map = _parse_kv_pairs(args.sample_overrides)

    out_bundle = (
        Path(args.out_bundle)
        if args.out_bundle
        else REPO_ROOT / "assets" / "heatmaps" / "bundles" / f"{args.dataset}_selected.npz"
    )
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[heatmaps] dataset={args.dataset} categories={categories} device={device}", flush=True)

    local_root: Path | None = None
    jsons_dir: Path | None = None
    work_root = Path(args.work_root)
    if args.dataset in ("mvtec_ad", "visa"):
        local_root = _resolve_local_dataset_root(args.dataset, args.data_root)
    else:
        if args.data_root:
            local_root = Path(args.data_root)
        hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        jsons_dir = ensure_realiad_jsons(work_root, local_root=local_root, hf_token=hf_token)

    encoder = load_dinov2_encoder("b14", device, max_block=8)
    records: list[dict] = []
    candidates_by_cat: dict[str, list[dict]] = {}

    for cat in categories:
        sel_mode = mode_map.get(cat, "best")
        should_cleanup = False
        try:
            if args.dataset == "mvtec_ad":
                split_full = load_mvtec_category(local_root, cat, mask_size=(256, 256))
                split, defect_types = _filter_anomalous_split(
                    split_full, max_test_samples=args.max_test_samples, seed=args.seed
                )
            elif args.dataset == "visa":
                split_full = load_visa_category(local_root, cat, mask_size=(256, 256))
                split, defect_types = _filter_anomalous_split(
                    split_full, max_test_samples=args.max_test_samples, seed=args.seed
                )
            else:
                assert jsons_dir is not None
                hf_token = args.hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
                cat_img_dir, should_cleanup = prepare_realiad_category_images(
                    cat, work_root, local_root=local_root, hf_token=hf_token
                )
                cap = args.max_test_samples if args.max_test_samples > 0 else 120
                split, defect_types = _load_realiad_split_fast(
                    cat_img_dir, jsons_dir, cat, max_test_samples=cap, seed=args.seed, mask_size=(256, 256)
                )

            print(
                f"[{args.dataset}/{cat}] train={len(split.train_paths)} test_anom={len(split.test_paths)} mode={sel_mode}",
                flush=True,
            )
            spectra, covs = _fit_streaming_spectra_and_covs(
                split.train_paths, encoder, device, batch_size=args.batch_size, workers=args.workers
            )
            enc_fp16 = encode_bank(spectra, "PCA-FP16", budget_kib=None)
            enc_gptq4 = encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64, covs=covs)
            bank_fp16 = load_bank(enc_fp16["payload"], device=device, compute_diagnostics=False)
            bank_gptq4 = load_bank(enc_gptq4["payload"], device=device, compute_diagnostics=False)
            e_norm_fp16 = compute_expected_normal_score(bank_fp16, covs)
            e_norm_gptq4 = compute_expected_normal_score(bank_gptq4, covs)

            sc_fp16, sc_gptq4, mp_fp16, mp_gptq4 = _score_test_paths(
                split.test_paths, encoder, bank_fp16, bank_gptq4, device,
                batch_size=args.batch_size, workers=args.workers,
            )
            rel_paths = [_relative_display_path(p, args.dataset, cat) for p in split.test_paths]
            ranked = rank_anomalous_samples(
                split.masks, mp_fp16, mp_gptq4, sc_fp16, sc_gptq4, rel_paths, defect_types
            )
            chosen = select_ranked_sample(
                ranked, mode=sel_mode, override_substring=sample_map.get(cat)
            )
            rgb_256 = _resize_rgb_full_frame(split.test_paths[chosen.index], (256, 256))
            kib_fp16 = float(len(enc_fp16["payload"]) / 1024.0)
            kib_gptq4 = float(len(enc_gptq4["payload"]) / 1024.0)

            print(
                f"  -> picked {chosen.rel_path} ({chosen.defect_type}) | "
                f"FP16 AUPRO@5={chosen.aupro5_fp16:.2f} AP={chosen.pixel_ap_fp16:.2f} ({kib_fp16:.1f} KiB) | "
                f"GPTQ4 AUPRO@5={chosen.aupro5_gptq4:.2f} AP={chosen.pixel_ap_gptq4:.2f} ({kib_gptq4:.2f} KiB)",
                flush=True,
            )

            records.append({
                "dataset": args.dataset,
                "category": cat,
                "selection_mode": sel_mode,
                "rel_path": chosen.rel_path,
                "defect_type": chosen.defect_type,
                "rgb_256": rgb_256,
                "gt_mask": split.masks[chosen.index],
                "map_fp16": mp_fp16[chosen.index],
                "map_gptq4": mp_gptq4[chosen.index],
                "img_score_fp16": chosen.score_fp16,
                "img_score_gptq4": chosen.score_gptq4,
                "img_aupro5_fp16": chosen.aupro5_fp16,
                "img_aupro5_gptq4": chosen.aupro5_gptq4,
                "img_pixel_ap_fp16": chosen.pixel_ap_fp16,
                "img_pixel_ap_gptq4": chosen.pixel_ap_gptq4,
                "kib_fp16": kib_fp16,
                "kib_gptq4": kib_gptq4,
                "norm_baseline_fp16": e_norm_fp16,
                "norm_baseline_gptq4": e_norm_gptq4,
            })

            sorted_cands = sorted(ranked, key=lambda r: r.aupro5_gptq4, reverse=(sel_mode != "worst"))
            candidates_by_cat[cat] = [
                {
                    "rel_path": r.rel_path,
                    "defect_type": r.defect_type,
                    "aupro5_gptq4": round(r.aupro5_gptq4, 2),
                    "pixel_ap_gptq4": round(r.pixel_ap_gptq4, 2),
                    "aupro5_fp16": round(r.aupro5_fp16, 2),
                    "defect_area_frac": round(r.defect_area_frac, 4),
                }
                for r in sorted_cands[:5]
            ]
        finally:
            if should_cleanup and not args.keep_realiad_cache:
                cleanup_realiad_category(work_root, cat)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    save_bundle(out_bundle, records, candidates_by_cat)
    print(f"[heatmaps] saved {len(records)} samples -> {out_bundle}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
