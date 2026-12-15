"""100% official train-split dataset loaders for MVTec AD and VisA (full-frame, 256x256).

Supports:
  - MVTec AD: standard ``<cat>/train/good``, ``<cat>/test/<defect>``, ``<cat>/ground_truth/<defect>``.
  - VisA: official ``split_csv/1cls.csv`` layout (preferred, exact 8,659 normal train images)
    with automatic fallback to MVTec-style converted directory layouts if ``1cls.csv`` is absent.
  - Automatic local dataset directory discovery when explicit root paths are not given.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import subprocess
import tarfile
from typing import Sequence

import numpy as np
from PIL import Image

OFFICIAL_DOWNLOAD_SPECS: dict[str, dict[str, str]] = {
    "mvtec_ad": {
        "primary_url": "https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/download/420938113-1629960298/mvtec_anomaly_detection.tar.xz",
        "fallback_hf_repo": "ProgrammerGnome/MVTecAD",
        "fallback_hf_file": "mvtec_anomaly_detection.tar.xz",
        "archive_name": "mvtec_anomaly_detection.tar.xz",
    },
    "visa": {
        "primary_url": "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
        "sha256": "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362",
        "archive_name": "VisA_20220922.tar",
    },
}

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
)

VISA_CATEGORIES: tuple[str, ...] = (
    "candle", "capsules", "cashew", "chewinggum",
    "fryum", "macaroni1", "macaroni2", "pcb1",
    "pcb2", "pcb3", "pcb4", "pipe_fryum",
)

EXPECTED_OFFICIAL_TRAIN_TOTALS: dict[str, int] = {
    "mvtec_ad": 3629,
    "visa": 8659,
}


@dataclass(frozen=True)
class ClassSplit:
    dataset: str
    category: str
    train_paths: list[Path]
    test_paths: list[Path]
    labels: np.ndarray  # (N_test,) int64 in {0, 1}
    masks: np.ndarray   # (N_test, H, W) bool


def resize_mask_full_frame(mask_path: Path, size_hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Resize binary defect mask with NEAREST interpolation and tiny-defect coverage fallback."""
    h, w = int(size_hw[0]), int(size_hw[1])
    with Image.open(mask_path) as m_img:
        gray = m_img.convert("L")
        raw_arr = np.asarray(gray) > 0
        resized = np.asarray(gray.resize((w, h), Image.Resampling.NEAREST)) > 0
        if raw_arr.any() and not resized.any():
            pixels = np.zeros((h, w), dtype=bool)
            ys, xs = np.nonzero(raw_arr)
            pixels[ys * h // raw_arr.shape[0], xs * w // raw_arr.shape[1]] = True
            resized = pixels
        return np.ascontiguousarray(resized, dtype=bool)


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _find_mask_for_mvtec_image(gt_dir: Path, img_path: Path) -> Path:
    """Resolve MVTec AD ground-truth mask path (standard ``<stem>_mask.png`` or fallback)."""
    for cand in (
        gt_dir / f"{img_path.stem}_mask.png",
        gt_dir / f"{img_path.stem}_mask{img_path.suffix}",
        gt_dir / f"{img_path.stem}.png",
        gt_dir / img_path.name,
    ):
        if cand.is_file():
            return cand
    matches = sorted(gt_dir.glob(f"{img_path.stem}*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Ground-truth mask not found for {img_path} in {gt_dir}")


def _iter_dirs_bounded(root: Path, max_depth: int = 4):
    """Breadth-first directory walk skipping image/mask leaf folders."""
    skip_names = {"train", "test", "ground_truth", "images", "masks", "normal", "anomaly", "good", ".git", "__pycache__"}
    queue: list[tuple[Path, int]] = [(root, 0)]
    while queue:
        cur, depth = queue.pop(0)
        yield cur
        if depth >= max_depth:
            continue
        try:
            children = sorted(p for p in cur.iterdir() if p.is_dir())
        except OSError:
            continue
        for ch in children:
            if ch.name.lower() in skip_names:
                continue
            queue.append((ch, depth + 1))


def find_mvtec_root(search_roots: Sequence[Path], *, max_depth: int = 4) -> Path | None:
    """Locate the directory containing the 15 MVTec AD category folders without scanning image files."""
    for base in search_roots:
        if not base.is_dir():
            continue
        for cand in _iter_dirs_bounded(base, max_depth=max_depth):
            if (cand / "bottle" / "train" / "good").is_dir() and (cand / "zipper" / "train" / "good").is_dir():
                return cand
    return None


def find_visa_root(search_roots: Sequence[Path], *, max_depth: int = 4) -> Path | None:
    """Locate the VisA root directory (preferring ``split_csv/1cls.csv``) without scanning image files."""
    fallback: Path | None = None
    for base in search_roots:
        if not base.is_dir():
            continue
        for cand in _iter_dirs_bounded(base, max_depth=max_depth):
            if (cand / "split_csv" / "1cls.csv").is_file():
                return cand
            if (cand / "1cls.csv").is_file() and fallback is None:
                fallback = cand.parent if cand.name == "split_csv" else cand
            if (
                fallback is None
                and (cand / "candle" / "train" / "good").is_dir()
                and (cand / "pcb4" / "train" / "good").is_dir()
            ):
                fallback = cand
    return fallback


def load_mvtec_category(
    mvtec_root: Path,
    category: str,
    *,
    mask_size: tuple[int, int] = (256, 256),
) -> ClassSplit:
    """Load 100% official train split and full test split for one MVTec AD category."""
    cat_dir = mvtec_root / category
    if not (cat_dir / "train" / "good").is_dir():
        raise FileNotFoundError(f"MVTec AD category directory not found: {cat_dir}")

    train_paths = _list_images(cat_dir / "train" / "good")
    if not train_paths:
        raise ValueError(f"No training images found in {cat_dir / 'train' / 'good'}")

    test_paths: list[Path] = []
    labels: list[int] = []
    masks: list[np.ndarray] = []
    h, w = int(mask_size[0]), int(mask_size[1])

    test_root = cat_dir / "test"
    for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        imgs = _list_images(defect_dir)
        is_good = defect_dir.name == "good"
        gt_dir = cat_dir / "ground_truth" / defect_dir.name
        for img_p in imgs:
            test_paths.append(img_p)
            if is_good:
                labels.append(0)
                masks.append(np.zeros((h, w), dtype=bool))
            else:
                labels.append(1)
                mask_p = _find_mask_for_mvtec_image(gt_dir, img_p)
                masks.append(resize_mask_full_frame(mask_p, mask_size))

    return ClassSplit(
        dataset="mvtec_ad",
        category=category,
        train_paths=train_paths,
        test_paths=test_paths,
        labels=np.asarray(labels, dtype=np.int64),
        masks=np.stack(masks, axis=0),
    )


def _find_visa_1cls_csv(visa_root: Path) -> Path | None:
    for cand in (visa_root / "split_csv" / "1cls.csv", visa_root / "1cls.csv"):
        if cand.is_file():
            return cand
    matches = list(visa_root.rglob("1cls.csv"))
    return matches[0] if matches else None


def _resolve_visa_relpath(visa_root: Path, rel: str) -> Path:
    p = visa_root / rel
    if p.is_file():
        return p
    # Some archives extract an extra VisA_20220922/ nesting layer
    for sub in visa_root.iterdir():
        if sub.is_dir() and (sub / rel).is_file():
            return sub / rel
    raise FileNotFoundError(f"Could not resolve VisA path {rel!r} under {visa_root}")


def load_visa_category(
    visa_root: Path,
    category: str,
    *,
    mask_size: tuple[int, int] = (256, 256),
) -> ClassSplit:
    """Load 100% official 1-class train/test split for one VisA category."""
    csv_path = _find_visa_1cls_csv(visa_root)
    if csv_path is None:
        # Fallback: MVTec-style directory layout (for pre-converted VisA mirrors)
        cat_dir = visa_root / category
        if (cat_dir / "train" / "good").is_dir():
            split = load_mvtec_category(visa_root, category, mask_size=mask_size)
            return ClassSplit(
                dataset="visa",
                category=category,
                train_paths=split.train_paths,
                test_paths=split.test_paths,
                labels=split.labels,
                masks=split.masks,
            )
        raise FileNotFoundError(
            f"Neither split_csv/1cls.csv nor MVTec-style {category}/train/good found under {visa_root}"
        )

    base_root = csv_path.parent.parent if csv_path.parent.name == "split_csv" else csv_path.parent
    train_paths: list[Path] = []
    test_paths: list[Path] = []
    labels: list[int] = []
    masks: list[np.ndarray] = []
    h, w = int(mask_size[0]), int(mask_size[1])

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["object"].strip() != category:
                continue
            split_name = row["split"].strip().lower()
            label_str = row["label"].strip().lower()
            img_rel = row["image"].strip()
            mask_rel = (row.get("mask") or "").strip()

            img_p = _resolve_visa_relpath(base_root, img_rel)
            if split_name == "train":
                if label_str == "normal":
                    train_paths.append(img_p)
            elif split_name == "test":
                test_paths.append(img_p)
                if label_str == "normal":
                    labels.append(0)
                    masks.append(np.zeros((h, w), dtype=bool))
                else:
                    labels.append(1)
                    if not mask_rel:
                        raise ValueError(f"Missing mask path for anomalous VisA test image {img_rel}")
                    mask_p = _resolve_visa_relpath(base_root, mask_rel)
                    masks.append(resize_mask_full_frame(mask_p, mask_size))

    if not train_paths or not test_paths:
        raise ValueError(f"Incomplete VisA split for {category}: train={len(train_paths)}, test={len(test_paths)}")

    return ClassSplit(
        dataset="visa",
        category=category,
        train_paths=train_paths,
        test_paths=test_paths,
        labels=np.asarray(labels, dtype=np.int64),
        masks=np.stack(masks, axis=0),
    )


def count_train_images(dataset: str, root: Path, categories: Sequence[str] | None = None) -> dict[str, int]:
    """Fast per-category train count check (never opens test masks from disk)."""
    cats = list(categories) if categories is not None else list(
        MVTEC_CATEGORIES if dataset == "mvtec_ad" else VISA_CATEGORIES
    )
    if dataset == "mvtec_ad":
        return {cat: len(_list_images(root / cat / "train" / "good")) for cat in cats}

    csv_path = _find_visa_1cls_csv(root)
    if csv_path is None:
        return {cat: len(_list_images(root / cat / "train" / "good")) for cat in cats}

    counts = {cat: 0 for cat in cats}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            obj = row["object"].strip()
            if obj in counts and row["split"].strip().lower() == "train" and row["label"].strip().lower() == "normal":
                counts[obj] += 1
    return counts


def verify_official_train_counts(dataset: str, root: Path, categories: Sequence[str] | None = None) -> dict[str, int]:
    """Return per-category train counts without reading any test masks."""
    return count_train_images(dataset, root, categories=categories)


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_curl(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if expected_sha256 is None or _file_sha256(dest) == expected_sha256:
            return dest
        dest.unlink()
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(
        ["curl", "-fL", "--retry", "4", "--retry-delay", "3", "-C", "-", "--connect-timeout", "30", "-o", str(tmp), url],
        check=True,
    )
    if expected_sha256 is not None:
        actual = _file_sha256(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dest.name}: {actual} != {expected_sha256}")
    tmp.replace(dest)
    return dest


def _safe_extract_tar(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_res = out_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (out_res / member.name).resolve()
            if not target.is_relative_to(out_res):
                raise ValueError(f"Unsafe tar member: {member.name}")
        tf.extractall(out_dir)


def ensure_official_dataset(
    dataset: str,
    dest_root: Path = Path("./datasets"),
    *,
    search_existing: Sequence[Path] = (Path("./datasets"),),
    delete_archive: bool = True,
) -> Path:
    """Find an existing official dataset or download + extract it into ``dest_root/<dataset>``.

    Verifies official 100% train counts (3,629 MVTec AD / 8,659 VisA).
    """
    finder = find_mvtec_root if dataset == "mvtec_ad" else find_visa_root
    expected_tot = EXPECTED_OFFICIAL_TRAIN_TOTALS[dataset]

    # 1) Reuse existing copy if it matches the exact official train count
    for base in (*search_existing, dest_root):
        found = finder([base])
        if found is not None:
            tot = sum(count_train_images(dataset, found).values())
            if tot == expected_tot:
                print(f"[{dataset}] Found verified official copy at {found} ({tot} train images)", flush=True)
                return found

    # 2) Download official archive into dest_root and extract
    spec = OFFICIAL_DOWNLOAD_SPECS[dataset]
    ds_dir = dest_root / dataset
    archive = dest_root / spec["archive_name"]
    print(f"[{dataset}] Downloading official archive to {archive} ...", flush=True)
    used_hf_cache = False
    try:
        _download_with_curl(spec["primary_url"], archive, spec.get("sha256"))
    except Exception as exc:
        if "fallback_hf_repo" not in spec:
            raise
        print(f"[{dataset}] Primary URL failed ({exc}); falling back to HuggingFace {spec['fallback_hf_repo']} ...", flush=True)
        from huggingface_hub import hf_hub_download

        archive = Path(hf_hub_download(
            repo_id=spec["fallback_hf_repo"],
            filename=spec["fallback_hf_file"],
            repo_type="dataset",
        ))
        used_hf_cache = True

    print(f"[{dataset}] Extracting {archive.name} -> {ds_dir} ...", flush=True)
    _safe_extract_tar(archive, ds_dir)
    if delete_archive and not used_hf_cache and archive.is_file():
        archive.unlink()

    resolved = finder([ds_dir])
    if resolved is None:
        raise RuntimeError(f"Extracted {dataset} into {ds_dir} but could not locate category root")
    tot = sum(count_train_images(dataset, resolved).values())
    if tot != expected_tot:
        raise RuntimeError(f"Official count check failed for {dataset} at {resolved}: {tot} != {expected_tot}")
    print(f"[{dataset}] Verified official 100% split at {resolved} ({tot} train images)", flush=True)
    return resolved
