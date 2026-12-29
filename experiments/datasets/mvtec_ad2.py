"""Official MVTec AD 2 public-split dataset loader (100% train/good, full-frame 256x256).

Directory layout expected under the MVTec AD 2 root:
  <root>/<category>/train/good/*.png
  <root>/<category>/test_public/good/*.png
  <root>/<category>/test_public/bad/*.png
  <root>/<category>/test_public/ground_truth/bad/*_mask.png

Resolution order in ``ensure_mvtec_ad2_dataset``:
  1. Explicit ``--ad2-root`` (extracted folder or packaged archive).
  2. Already-extracted folder under ``/kaggle/input``, ``/tmp/sc203_ad2_data``, or ``./datasets``.
  3. Packaged archive (`.tar.gz`/`.tar`/`.zip`) found in mounted input directories.
  4. Explicit ``--ad2-url`` (streaming HTTP(S) tar extraction of ``train/good`` + ``test_public``
     without writing the 32.7 GB archive to disk, or Google Drive link/ID via ``gdown``).
  5. Automatic ungated HuggingFace fallback (``pjramg/MVTecAD2_FO``, ~15.2 GiB lossless PNGs +
     embedded full-resolution ground-truth masks; verified exact 8-class public split:
     2,528 train/good, 379 test_public/good, 705 test_public/bad).

Notes:
  - Strictly uses ``train/good`` for training (never leaks ``validation/good``).
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from typing import Sequence
from zipfile import ZipFile
import zlib

import numpy as np
from PIL import Image

from experiments.datasets.mvtec_visa import (
    ClassSplit,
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

HF_MVTEC_AD2_REPO = "pjramg/MVTecAD2_FO"

# Exact official MVTec AD 2 public split counts (train/good, test_public/good, test_public/bad)
EXPECTED_AD2_PUBLIC_COUNTS: dict[str, tuple[int, int, int]] = {
    "can": (412, 72, 90),
    "fabric": (387, 66, 90),
    "fruit_jelly": (263, 20, 60),
    "rice": (313, 42, 90),
    "sheet_metal": (137, 24, 90),
    "vial": (291, 35, 105),
    "wallplugs": (293, 60, 90),
    "walnuts": (432, 60, 90),
}

# Approximate total images (train/good + test_public) for balanced 2-GPU LPT scheduling
MVTEC_AD2_IMG_WEIGHTS: dict[tuple[str, str], int] = {
    ("mvtec_ad2", cat): sum(cnts) for cat, cnts in EXPECTED_AD2_PUBLIC_COUNTS.items()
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


def _is_public_member_path(name: str) -> bool:
    """Return True if a tar/zip member belongs to train/good or test_public (skipping test_private/validation)."""
    parts = [p for p in Path(name).parts if p not in ("", ".")]
    for i, p in enumerate(parts):
        if p == "test_public":
            return True
        if p == "train" and i + 1 < len(parts) and parts[i + 1] == "good":
            return True
    return False


def _safe_extract_archive(archive: Path, out_dir: Path, *, public_only: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_res = out_dir.resolve()
    lname = archive.name.lower()
    if lname.endswith(".zip"):
        with ZipFile(archive, "r") as zf:
            members = []
            for info in zf.infolist():
                target = (out_res / info.filename).resolve()
                if not target.is_relative_to(out_res):
                    raise ValueError(f"Unsafe zip member: {info.filename}")
                if not public_only or info.is_dir() or _is_public_member_path(info.filename):
                    members.append(info)
            zf.extractall(out_dir, members=members)
    else:
        if not public_only:
            _safe_extract_tar(archive, out_dir)
            return
        with tarfile.open(archive, "r:*") as tf:
            for member in tf.getmembers():
                target = (out_res / member.name).resolve()
                if not target.is_relative_to(out_res):
                    raise ValueError(f"Unsafe tar member: {member.name}")
                if member.isdir() or _is_public_member_path(member.name):
                    tf.extract(member, out_dir)


def _stream_extract_tar_url(url: str, out_dir: Path, *, public_only: bool = True) -> None:
    """Stream-extract a remote .tar/.tar.gz/.tar.xz URL directly without storing the 32.7 GB archive on disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_res = out_dir.resolve()
    proc = subprocess.Popen(
        ["curl", "-fL", "--retry", "4", "--retry-delay", "3", "--connect-timeout", "30", url],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|*") as tf:
            for member in tf:
                target = (out_res / member.name).resolve()
                if not target.is_relative_to(out_res):
                    raise ValueError(f"Unsafe tar member: {member.name}")
                if member.isdir() or not public_only or _is_public_member_path(member.name):
                    tf.extract(member, out_dir)
    finally:
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Streaming curl download failed (exit={rc}) for {url}")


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


def _download_ad2_from_url(ad2_url: str, dest_root: Path, ds_dir: Path, *, delete_archive: bool = True) -> None:
    """Download + extract MVTec AD 2 from a direct HTTP(S) URL (streaming tar) or Google Drive share link/ID."""
    dest_root.mkdir(parents=True, exist_ok=True)
    gid = _extract_gdrive_id(ad2_url)
    if gid is not None:
        try:
            import gdown  # type: ignore[import-not-found]
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown  # type: ignore[import-not-found]
        out_path = gdown.download(id=gid, output=str(dest_root / "mvtec_ad_2_gdrive.archive"), quiet=False, fuzzy=True)
        if not out_path or not Path(out_path).is_file():
            raise RuntimeError(f"gdown failed to download MVTec AD 2 from Google Drive id={gid!r}")
        p = Path(out_path)
        head = p.read_bytes()[:4]
        if head.startswith(b"PK\x03\x04") and not p.name.lower().endswith(".zip"):
            zp = p.with_suffix(".zip")
            p.replace(zp)
            p = zp
        _safe_extract_archive(p, ds_dir, public_only=True)
        if delete_archive and p.is_file():
            p.unlink()
        return

    clean_name = ad2_url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1].lower()
    if clean_name.endswith(".zip"):
        from experiments.datasets.mvtec_visa import _download_with_curl

        archive = _download_with_curl(ad2_url, dest_root / clean_name)
        _safe_extract_archive(archive, ds_dir, public_only=True)
        if delete_archive and archive.is_file():
            archive.unlink()
        return

    # Stream-extract tar/tar.gz/tar.xz directly without writing 32.7 GB archive to disk
    print("[mvtec_ad2] Streaming remote tar directly (extracting train/good + test_public only) ...", flush=True)
    _stream_extract_tar_url(ad2_url, ds_dir, public_only=True)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    try:
        os.symlink(src.resolve(), dst)
        return
    except OSError:
        shutil.copy2(src, dst)


def _decode_fiftyone_mask(mask_obj: dict) -> np.ndarray:
    """Decode FiftyOne MongoDB-extended-JSON zlib-compressed NumPy binary mask."""
    b64 = mask_obj["$binary"]["base64"]
    raw = zlib.decompress(base64.b64decode(b64))
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    return np.asarray(arr > 0, dtype=np.uint8) * 255


def materialize_mvtec_ad2_from_fiftyone_dir(
    hf_dir: Path,
    out_dir: Path,
    *,
    verify_counts: bool = True,
) -> Path:
    """Reorganize a downloaded ``pjramg/MVTecAD2_FO`` directory into standard MVTec AD 2 layout.

    Uses hardlinks (zero extra disk space for the ~14 GiB PNG images) and decodes the 705
    embedded full-resolution ground-truth masks into ``<cat>/test_public/ground_truth/bad/``.
    Strictly skips ``validation`` images so zero validation leakage can occur.
    """
    samples_path = hf_dir / "samples.json"
    if not samples_path.is_file():
        raise FileNotFoundError(f"Expected {samples_path} in FiftyOne MVTec AD 2 mirror")

    sentinel = out_dir / ".READY_OK"
    if sentinel.is_file():
        found = find_mvtec_ad2_root([out_dir], min_categories=1)
        if found is not None:
            return found

    doc = json.loads(samples_path.read_text(encoding="utf-8"))
    samples = doc.get("samples", [])
    n_train = 0
    n_good = 0
    n_bad = 0

    for s in samples:
        folder_type = str(s.get("folder_type", "")).strip()
        if folder_type not in ("train", "test_public"):
            continue
        cat = str((s.get("category_label") or {}).get("label", "")).strip()
        defect = str((s.get("defect_label") or {}).get("label", "")).strip()
        rel_fp = str(s.get("filepath", "")).strip()
        if not cat or not rel_fp:
            continue
        src_img = hf_dir / rel_fp
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing image referenced in samples.json: {src_img}")
        fname = Path(rel_fp).name

        if folder_type == "train":
            if defect != "good":
                continue
            _link_or_copy(src_img, out_dir / cat / "train" / "good" / fname)
            n_train += 1
        else:
            if defect == "good":
                _link_or_copy(src_img, out_dir / cat / "test_public" / "good" / fname)
                n_good += 1
            else:
                _link_or_copy(src_img, out_dir / cat / "test_public" / "bad" / fname)
                mask_dst = out_dir / cat / "test_public" / "ground_truth" / "bad" / f"{Path(fname).stem}_mask.png"
                if not mask_dst.is_file():
                    seg = s.get("segmentation") or {}
                    mask_arr = _decode_fiftyone_mask(seg["mask"])
                    mask_dst.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(mask_arr, mode="L").save(mask_dst)
                n_bad += 1

    if verify_counts:
        for cat, (exp_tr, exp_g, exp_b) in EXPECTED_AD2_PUBLIC_COUNTS.items():
            got = (
                len(_list_images(out_dir / cat / "train" / "good")),
                len(_list_images(out_dir / cat / "test_public" / "good")),
                len(_list_images(out_dir / cat / "test_public" / "bad")),
            )
            if got != (exp_tr, exp_g, exp_b):
                raise RuntimeError(
                    f"MVTec AD 2 count mismatch for {cat}: got (train,good,bad)={got}, expected {(exp_tr, exp_g, exp_b)}"
                )

    sentinel.write_text(f"train={n_train} good={n_good} bad={n_bad}\n", encoding="utf-8")
    print(
        f"[mvtec_ad2] Materialized {HF_MVTEC_AD2_REPO} -> {out_dir} "
        f"(train={n_train}, test_public good={n_good}, bad={n_bad})",
        flush=True,
    )
    return out_dir


def download_mvtec_ad2_from_hf(dest_root: Path) -> Path:
    """Download ungated ``pjramg/MVTecAD2_FO`` (~15.2 GiB) from HuggingFace and materialize standard layout."""
    from huggingface_hub import snapshot_download

    hf_dir = dest_root / "hf_mvtec_ad2_fo"
    ds_dir = dest_root / "mvtec_ad2"
    sentinel = ds_dir / ".READY_OK"
    if sentinel.is_file() and find_mvtec_ad2_root([ds_dir]) is not None:
        return ds_dir

    print(
        f"[mvtec_ad2] Downloading MVTec AD 2 public split from HuggingFace ({HF_MVTEC_AD2_REPO}, ~15.2 GiB) ...",
        flush=True,
    )
    snapshot_download(
        repo_id=HF_MVTEC_AD2_REPO,
        repo_type="dataset",
        allow_patterns=["samples.json", "data/*"],
        local_dir=str(hf_dir),
        max_workers=16,
    )
    return materialize_mvtec_ad2_from_fiftyone_dir(hf_dir, ds_dir, verify_counts=True)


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
    allow_hf_fallback: bool = True,
    delete_archive: bool = True,
) -> Path:
    """Locate or download + materialize MVTec AD 2 and verify its public splits.

    Resolution order:
      1. Explicit ``ad2_root`` (extracted folder or archive).
      2. Already-extracted folder under ``search_existing`` / ``dest_root``.
      3. Packaged archive (`.tar.gz`/`.tar`/`.zip`) found in ``search_existing`` / ``dest_root``.
      4. Explicit ``ad2_url`` (streaming HTTP(S) tar extraction or Google Drive share link/ID).
      5. Automatic HuggingFace mirror (``pjramg/MVTecAD2_FO``, ungated, exact 8-class public split).
    """
    # 1) Explicit root
    if ad2_root is not None:
        explicit = Path(ad2_root)
        if explicit.is_file():
            ds_dir = dest_root / "mvtec_ad2"
            print(f"[mvtec_ad2] Extracting archive {explicit} -> {ds_dir} ...", flush=True)
            _safe_extract_archive(explicit, ds_dir, public_only=True)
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
        print(f"[mvtec_ad2] Extracting local archive {archive_found} -> {ds_dir} (public splits only) ...", flush=True)
        _safe_extract_archive(archive_found, ds_dir, public_only=True)
        found = find_mvtec_ad2_root([ds_dir])
        if found is not None:
            tot = sum(count_mvtec_ad2_train_images(found).values())
            print(f"[mvtec_ad2] Ready at {found} ({tot} train/good images)", flush=True)
            return found

    # 4) Explicit URL or Google Drive ID
    if ad2_url.strip():
        ds_dir = dest_root / "mvtec_ad2"
        _download_ad2_from_url(ad2_url.strip(), dest_root, ds_dir, delete_archive=delete_archive)
        found = find_mvtec_ad2_root([ds_dir])
        if found is not None:
            tot = sum(count_mvtec_ad2_train_images(found).values())
            print(f"[mvtec_ad2] Ready at {found} ({tot} train/good images)", flush=True)
            return found
        raise RuntimeError(f"Downloaded and extracted {ad2_url}, but could not locate MVTec AD 2 category root in {ds_dir}")

    # 5) Automatic ungated HuggingFace fallback (exact 8-class MVTec AD 2 public split)
    if allow_hf_fallback:
        return download_mvtec_ad2_from_hf(dest_root)

    raise FileNotFoundError(
        "MVTec AD 2 dataset not found locally. Pass --ad2-root, --ad2-url, or enable allow_hf_fallback."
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
