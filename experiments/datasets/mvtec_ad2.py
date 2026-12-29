"""Official MVTec AD 2 public-split dataset loader (100% train/good, full-frame 256x256).

Directory layout expected under the MVTec AD 2 root:
  <root>/<category>/train/good/*.png
  <root>/<category>/test_public/good/*.png
  <root>/<category>/test_public/bad/*.png
  <root>/<category>/test_public/ground_truth/bad/*_mask.png

Notes:
  - Strictly uses ``train/good`` for training (never leaks ``validation/good``).
  - MVTec requires registration at https://www.mvtec.com/company/research/datasets/mvtec-ad-2
    and deprecated anonymous mydrive.ch direct links (HTTP 404). On Kaggle, attach an
    MVTec AD 2 dataset via '+ Add Input' (extracted folder or packaged archive), or pass
    ``--ad2-root`` / ``--ad2-url`` (direct download URL or Google Drive share link/ID).
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
from typing import Sequence
from zipfile import ZipFile

import numpy as np

from experiments.datasets.mvtec_visa import (
    ClassSplit,
    _download_with_curl,
    _iter_dirs_bounded,
    _list_images,
    _safe_extract_tar,
    resize_mask_full_frame,
)

MVTEC_AD2_CATEGORIES: tuple[str, ...] = (
    "can",
    "fabric",
    "fruit_jelly",
    "rice",
    "sheet_metal",
    "vial",
    "wallplugs",
    "walnuts",
)

# Approximate total images (train/good + test_public) for balanced 2-GPU LPT scheduling
MVTEC_AD2_IMG_WEIGHTS: dict[tuple[str, str], int] = {
    ("mvtec_ad2", "can"): 580,
    ("mvtec_ad2", "fabric"): 540,
    ("mvtec_ad2", "fruit_jelly"): 340,
    ("mvtec_ad2", "rice"): 440,
    ("mvtec_ad2", "sheet_metal"): 280,
    ("mvtec_ad2", "vial"): 430,
    ("mvtec_ad2", "wallplugs"): 440,
    ("mvtec_ad2", "walnuts"): 390,
}

_ARCHIVE_PATTERNS: tuple[str, ...] = (
    "mvtec_ad_2*.tar.gz",
    "mvtec_ad_2*.tgz",
    "mvtec_ad_2*.tar.xz",
    "mvtec_ad_2*.tar",
    "mvtec_ad_2*.zip",
    "mvtec-ad-2*.tar.gz",
    "mvtec-ad-2*.zip",
    "mvtec_ad2*.tar.gz",
    "mvtec_ad2*.zip",
)


def _is_valid_ad2_cat_dir(cat_dir: Path) -> bool:
    return (
        (cat_dir / "train" / "good").is_dir()
        and (cat_dir / "test_public" / "good").is_dir()
        and (cat_dir / "test_public" / "bad").is_dir()
    )


def find_mvtec_ad2_root(
    search_roots: Sequence[Path],
    *,
    max_depth: int = 5,
    min_categories: int = 4,
) -> Path | None:
    """Locate the directory containing MVTec AD 2 category folders without scanning image files."""
    best_cand: Path | None = None
    best_count = 0
    for base in search_roots:
        if not base.is_dir():
            continue
        for cand in _iter_dirs_bounded(base, max_depth=max_depth):
            n_ok = sum(1 for cat in MVTEC_AD2_CATEGORIES if _is_valid_ad2_cat_dir(cand / cat))
            if n_ok == len(MVTEC_AD2_CATEGORIES):
                return cand
            if n_ok >= min_categories and n_ok > best_count:
                best_count = n_ok
                best_cand = cand
    return best_cand


def find_mvtec_ad2_archive(search_roots: Sequence[Path], *, max_depth: int = 3) -> Path | None:
    """Locate a packaged MVTec AD 2 archive (.tar.gz/.tar.xz/.tar/.zip) in mounted input directories."""
    for base in search_roots:
        if not base.is_dir():
            continue
        for cand_dir in _iter_dirs_bounded(base, max_depth=max_depth):
            for pat in _ARCHIVE_PATTERNS:
                hits = sorted(p for p in cand_dir.glob(pat) if p.is_file())
                if hits:
                    return hits[0]
    return None


def _safe_extract_archive(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_res = out_dir.resolve()
    lname = archive.name.lower()
    if lname.endswith(".zip"):
        with ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                target = (out_res / info.filename).resolve()
                if not target.is_relative_to(out_res):
                    raise ValueError(f"Unsafe zip member: {info.filename}")
            zf.extractall(out_dir)
    else:
        _safe_extract_tar(archive, out_dir)


def _extract_gdrive_id(url_or_id: str) -> str | None:
    s = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{20,}", s):
        return s
    m = re.search(r"drive\.google\.com/file/d/([A-Za-z0-9_-]+)", s)
    if m:
        return m.group(1)
    m = re.search(r"drive\.google\.com/open\?id=([A-Za-z0-9_-]+)", s)
    if m:
        return m.group(1)
    m = re.search(r"drive\.google\.com/uc\?.*id=([A-Za-z0-9_-]+)", s)
    if m:
        return m.group(1)
    return None


def _download_ad2_archive(ad2_url: str, dest_dir: Path) -> Path:
    """Download MVTec AD 2 archive from a direct HTTP(S) URL or Google Drive share link/ID."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    gid = _extract_gdrive_id(ad2_url)
    if gid is not None:
        try:
            import gdown  # type: ignore[import-not-found]
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown  # type: ignore[import-not-found]
        out_path = gdown.download(id=gid, output=str(dest_dir / "mvtec_ad_2_gdrive.archive"), quiet=False, fuzzy=True)
        if not out_path or not Path(out_path).is_file():
            raise RuntimeError(f"gdown failed to download MVTec AD 2 from Google Drive id={gid!r}")
        p = Path(out_path)
        # Detect zip vs tar magic bytes so extractor chooses cleanly
        head = p.read_bytes()[:4]
        if head.startswith(b"PK\x03\x04") and not p.name.lower().endswith(".zip"):
            zp = p.with_suffix(".zip")
            p.replace(zp)
            return zp
        return p

    # Direct HTTP(S) URL
    clean_name = ad2_url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    if not any(clean_name.lower().endswith(ext) for ext in (".tar.gz", ".tgz", ".tar.xz", ".tar", ".zip")):
        clean_name = "mvtec_ad_2.tar.gz"
    return _download_with_curl(ad2_url, dest_dir / clean_name)


def count_mvtec_ad2_train_images(
    ad2_root: Path,
    categories: Sequence[str] | None = None,
) -> dict[str, int]:
    cats = list(categories) if categories is not None else list(MVTEC_AD2_CATEGORIES)
    return {cat: len(_list_images(ad2_root / cat / "train" / "good")) for cat in cats}


def ensure_mvtec_ad2_dataset(
    dest_root: Path = Path("/tmp/sc203_ad2_data"),
    *,
    search_existing: Sequence[Path] = (Path("/kaggle/input"), Path("./datasets")),
    ad2_root: Path | None = None,
    ad2_url: str = "",
    delete_archive: bool = True,
) -> Path:
    """Locate or download + extract MVTec AD 2 and verify its public splits.

    Resolution order:
      1. Explicit ``ad2_root`` (directly or nested inside it).
      2. Already-extracted folder under ``search_existing`` / ``dest_root``.
      3. Packaged archive (`.tar.gz`/`.tar`/`.zip`) found in ``search_existing`` / ``dest_root``.
      4. Explicit ``ad2_url`` (direct URL from mvtec.com registration or Google Drive share link/ID).
    """
    # 1) Explicit root
    if ad2_root is not None:
        explicit = Path(ad2_root)
        if explicit.is_file():
            ds_dir = dest_root / "mvtec_ad2"
            print(f"[mvtec_ad2] Extracting archive {explicit} -> {ds_dir} ...", flush=True)
            _safe_extract_archive(explicit, ds_dir)
            found = find_mvtec_ad2_root([ds_dir], min_categories=1)
            if found is not None:
                return found
            raise RuntimeError(f"Extracted {explicit} into {ds_dir}, but could not locate MVTec AD 2 categories")
        found = find_mvtec_ad2_root([explicit], min_categories=1)
        if found is not None:
            tot = sum(count_mvtec_ad2_train_images(found).values())
            print(f"[mvtec_ad2] Using explicit root {found} ({tot} train/good images)", flush=True)
            return found
        raise FileNotFoundError(
            f"Explicit --ad2-root={explicit} does not contain MVTec AD 2 folders (<cat>/train/good + test_public/good+bad)"
        )

    # 2) Auto-discover extracted copy
    all_roots = [*search_existing, dest_root]
    found = find_mvtec_ad2_root(all_roots)
    if found is not None:
        tot = sum(count_mvtec_ad2_train_images(found).values())
        print(f"[mvtec_ad2] Found extracted dataset at {found} ({tot} train/good images)", flush=True)
        return found

    # 3) Auto-discover packaged archive (e.g. attached via Kaggle Input)
    archive_found = find_mvtec_ad2_archive(all_roots)
    if archive_found is not None:
        ds_dir = dest_root / "mvtec_ad2"
        print(f"[mvtec_ad2] Extracting local archive {archive_found} -> {ds_dir} ...", flush=True)
        _safe_extract_archive(archive_found, ds_dir)
        found = find_mvtec_ad2_root([ds_dir])
        if found is not None:
            tot = sum(count_mvtec_ad2_train_images(found).values())
            print(f"[mvtec_ad2] Ready at {found} ({tot} train/good images)", flush=True)
            return found

    # 4) Explicit URL or Google Drive ID
    if ad2_url.strip():
        ds_dir = dest_root / "mvtec_ad2"
        print(f"[mvtec_ad2] Downloading archive from AD2_ARCHIVE_URL ...", flush=True)
        archive = _download_ad2_archive(ad2_url.strip(), dest_root)
        print(f"[mvtec_ad2] Extracting {archive.name} -> {ds_dir} ...", flush=True)
        _safe_extract_archive(archive, ds_dir)
        if delete_archive and archive.is_file():
            archive.unlink()
        found = find_mvtec_ad2_root([ds_dir])
        if found is not None:
            tot = sum(count_mvtec_ad2_train_images(found).values())
            print(f"[mvtec_ad2] Ready at {found} ({tot} train/good images)", flush=True)
            return found
        raise RuntimeError(f"Downloaded and extracted {ad2_url}, but could not locate MVTec AD 2 category root in {ds_dir}")

    raise FileNotFoundError(
        "MVTec AD 2 dataset not found locally (MVTec removed anonymous mydrive.ch links -> HTTP 404).\n"
        "Please provide MVTec AD 2 using one of these two options:\n"
        "  Option A (Recommended on Kaggle): Click '+ Add Input' -> attach an MVTec AD 2 Kaggle dataset\n"
        "           (either extracted folders or mvtec_ad_2.tar.gz), then re-run.\n"
        "  Option B: Set AD2_ARCHIVE_URL (or --ad2-url) to a direct download link from\n"
        "           https://www.mvtec.com/company/research/datasets/mvtec-ad-2 or a Google Drive share link/ID,\n"
        "           or pass --ad2-root /path/to/mvtec_ad_2."
    )


def _find_ad2_mask(gt_bad_dir: Path, img_path: Path) -> Path:
    for cand in (
        gt_bad_dir / f"{img_path.stem}_mask.png",
        gt_bad_dir / f"{img_path.stem}_mask{img_path.suffix}",
        gt_bad_dir / f"{img_path.stem}.png",
        gt_bad_dir / img_path.name,
    ):
        if cand.is_file():
            return cand
    matches = sorted(gt_bad_dir.glob(f"{img_path.stem}*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"MVTec AD 2 ground-truth mask not found for {img_path} in {gt_bad_dir}")


def load_mvtec_ad2_public_category(
    ad2_root: Path,
    category: str,
    *,
    mask_size: tuple[int, int] = (256, 256),
) -> ClassSplit:
    """Load 100% official train/good and full test_public (good + bad) for one MVTec AD 2 category."""
    cat_dir = ad2_root / category
    if not _is_valid_ad2_cat_dir(cat_dir):
        raise FileNotFoundError(
            f"MVTec AD 2 category {category!r} incomplete under {ad2_root} "
            "(expected train/good, test_public/good, test_public/bad)"
        )

    train_paths = _list_images(cat_dir / "train" / "good")
    if not train_paths:
        raise ValueError(f"No training images found in {cat_dir / 'train' / 'good'}")

    pub_good = _list_images(cat_dir / "test_public" / "good")
    pub_bad = _list_images(cat_dir / "test_public" / "bad")
    if not pub_good or not pub_bad:
        raise ValueError(
            f"Incomplete MVTec AD 2 test_public for {category!r}: good={len(pub_good)}, bad={len(pub_bad)}"
        )

    gt_bad_dir = cat_dir / "test_public" / "ground_truth" / "bad"
    h, w = int(mask_size[0]), int(mask_size[1])

    test_paths: list[Path] = []
    labels: list[int] = []
    masks: list[np.ndarray] = []

    for img_p in pub_good:
        test_paths.append(img_p)
        labels.append(0)
        masks.append(np.zeros((h, w), dtype=bool))

    for img_p in pub_bad:
        test_paths.append(img_p)
        labels.append(1)
        mask_p = _find_ad2_mask(gt_bad_dir, img_p)
        masks.append(resize_mask_full_frame(mask_p, mask_size))

    return ClassSplit(
        dataset="mvtec_ad2",
        category=category,
        train_paths=train_paths,
        test_paths=test_paths,
        labels=np.asarray(labels, dtype=np.int64),
        masks=np.stack(masks, axis=0),
    )
