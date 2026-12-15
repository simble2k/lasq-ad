"""Real-IAD per-category streaming loader (disk-safe for 15–70 GB local SSDs).

Downloads and extracts ONE Real-IAD category at a time from HuggingFace (``Real-IAD/Real-IAD``)
or reads from an existing local/mounted directory, parses the official 5-view split from
``realiad_jsons/<category>.json``, and deletes temporary category files right after evaluation
so peak disk usage stays under ~4 GB (instead of >100 GB for the full dataset).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import zipfile
from typing import Sequence

import numpy as np

def _ensure_repo_on_path() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


_ensure_repo_on_path()

from experiments.datasets.mvtec_visa import ClassSplit, resize_mask_full_frame  # noqa: E402

REALIAD_CATEGORIES: tuple[str, ...] = (
    "audiojack",
    "bottle_cap",
    "button_battery",
    "end_cap",
    "eraser",
    "fire_hood",
    "mint",
    "mounts",
    "pcb",
    "phone_battery",
    "plastic_nut",
    "plastic_plug",
    "porcelain_doll",
    "regulator",
    "rolled_strip_base",
    "sim_card_set",
    "switch",
    "tape",
    "terminalblock",
    "toothbrush",
    "toy",
    "toy_brick",
    "transistor1",
    "u_block",
    "usb",
    "usb_adaptor",
    "vcpill",
    "wooden_beads",
    "woodstick",
    "zipper",
)

DEFAULT_HF_REPO = "Real-IAD/Real-IAD"
DEFAULT_HF_SUBDIR = "realiad_1024"


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_res = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_res / member.filename).resolve()
            if not target.is_relative_to(dest_res):
                raise ValueError(f"Unsafe zip path: {member.filename}")
        zf.extractall(dest_dir)


def _find_json_file(jsons_dir: Path, category: str) -> Path | None:
    for cand in (
        jsons_dir / f"{category}.json",
        jsons_dir / "realiad_jsons" / f"{category}.json",
        jsons_dir / "realiad_jsons" / "realiad_jsons" / f"{category}.json",
    ):
        if cand.is_file():
            return cand
    matches = list(jsons_dir.rglob(f"{category}.json"))
    # Prefer standard all-5-view split (not _sv or _fuiad)
    for m in matches:
        p_str = str(m).lower()
        if "_sv" not in p_str and "fuiad" not in p_str:
            return m
    return matches[0] if matches else None


def ensure_realiad_jsons(
    work_root: Path,
    *,
    local_root: Path | None = None,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_token: str | None = None,
) -> Path:
    """Return directory containing official Real-IAD ``<category>.json`` split files."""
    if local_root is not None:
        for cand in (local_root / "realiad_jsons", local_root):
            if cand.is_dir() and _find_json_file(cand, "audiojack") is not None:
                return cand

    jsons_dir = work_root / "realiad_jsons"
    if jsons_dir.is_dir() and _find_json_file(jsons_dir, "audiojack") is not None:
        return jsons_dir

    from huggingface_hub import hf_hub_download

    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    print(f"[Real-IAD] Downloading realiad_jsons.zip from {hf_repo} ...", flush=True)
    zip_file = None
    last_err: Exception | None = None
    for remote_name in ("realiad_jsons.zip", "realiad_jsons/realiad_jsons.zip"):
        try:
            zip_file = Path(hf_hub_download(
                repo_id=hf_repo,
                filename=remote_name,
                repo_type="dataset",
                token=token,
                local_dir=str(work_root / "_hf_dl"),
            ))
            break
        except Exception as exc:
            last_err = exc
    if zip_file is None:
        raise RuntimeError(
            f"Failed to download realiad_jsons.zip from {hf_repo}. "
            f"Make sure HF_TOKEN is set and you accepted access at https://huggingface.co/datasets/{hf_repo}. "
            f"Last error: {last_err}"
        )

    _safe_extract_zip(zip_file, jsons_dir)
    zip_file.unlink(missing_ok=True)
    if _find_json_file(jsons_dir, "audiojack") is None:
        raise FileNotFoundError(f"Extracted {zip_file} into {jsons_dir} but audiojack.json was not found")
    return jsons_dir


def _resolve_realiad_image_dir(base_dir: Path, category: str) -> Path | None:
    for cand in (
        base_dir / category,
        base_dir / "realiad_1024" / category,
        base_dir / "realiad_512" / category,
        base_dir / "realiad_256" / category,
        base_dir / "realiad_raw" / category,
    ):
        if cand.is_dir() and ((cand / "OK").is_dir() or (cand / "NG").is_dir()):
            return cand
    if base_dir.is_dir() and ((base_dir / "OK").is_dir() or (base_dir / "NG").is_dir()):
        return base_dir
    return None


def prepare_realiad_category_images(
    category: str,
    work_root: Path,
    *,
    local_root: Path | None = None,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_subdir: str = DEFAULT_HF_SUBDIR,
    hf_token: str | None = None,
) -> tuple[Path, bool]:
    """Ensure ``category`` images exist on disk; returns ``(cat_img_dir, should_cleanup_after)``."""
    if local_root is not None:
        existing = _resolve_realiad_image_dir(local_root, category)
        if existing is not None:
            return existing, False

    cat_work = work_root / "categories" / category
    existing_tmp = _resolve_realiad_image_dir(cat_work, category)
    if existing_tmp is not None:
        return existing_tmp, True

    from huggingface_hub import hf_hub_download

    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    dl_dir = work_root / "_hf_dl"
    dl_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        f"{hf_subdir}/{category}.zip",
        f"{hf_subdir}/{category}.tar.gz",
        f"{hf_subdir}/{category}.tar",
        f"{category}.zip",
    ]
    archive_path: Path | None = None
    last_err: Exception | None = None
    for remote_name in candidates:
        try:
            print(f"[Real-IAD/{category}] Downloading {remote_name} from {hf_repo} ...", flush=True)
            archive_path = Path(hf_hub_download(
                repo_id=hf_repo,
                filename=remote_name,
                repo_type="dataset",
                token=token,
                local_dir=str(dl_dir),
            ))
            break
        except Exception as exc:
            last_err = exc

    if archive_path is None:
        raise RuntimeError(
            f"Could not download {category} from {hf_repo} (tried {candidates}). "
            f"Check HF_TOKEN and dataset access. Last error: {last_err}"
        )

    cat_work.mkdir(parents=True, exist_ok=True)
    print(f"[Real-IAD/{category}] Extracting {archive_path.name} -> {cat_work} ...", flush=True)
    if archive_path.suffix == ".zip":
        _safe_extract_zip(archive_path, cat_work)
    else:
        import tarfile
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(cat_work)

    # Remove downloaded archive immediately to keep disk usage minimal
    archive_path.unlink(missing_ok=True)
    # Also clear HF hub cache copy if it created a symlink/blob
    resolved = _resolve_realiad_image_dir(cat_work, category)
    if resolved is None:
        # Handle archives that extract directly into OK/NG or nested <category>/<category>
        for sub in cat_work.rglob("OK"):
            if sub.is_dir():
                resolved = sub.parent
                break
    if resolved is None:
        raise FileNotFoundError(f"Extracted {archive_path.name} into {cat_work} but could not find OK/NG folders")
    return resolved, True


def cleanup_realiad_category(work_root: Path, category: str) -> None:
    """Delete extracted temporary images and HF download cache for ``category``."""
    cat_work = work_root / "categories" / category
    if cat_work.exists():
        shutil.rmtree(cat_work, ignore_errors=True)
    dl_dir = work_root / "_hf_dl"
    if dl_dir.exists():
        shutil.rmtree(dl_dir, ignore_errors=True)


def _resolve_entry_path(cat_img_dir: Path, rel_path: str, prefix: str) -> Path:
    rel = rel_path.replace("\\", "/").lstrip("/")
    candidates = [
        cat_img_dir / rel,
        cat_img_dir.parent / rel,
    ]
    if prefix:
        pref = prefix.replace("\\", "/").strip("/")
        if rel.startswith(pref + "/"):
            stripped = rel[len(pref) + 1 :]
            candidates.insert(0, cat_img_dir / stripped)
        else:
            candidates.append(cat_img_dir / pref / rel)
            candidates.append(cat_img_dir.parent / pref / rel)

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Real-IAD file not found for rel={rel_path!r} (prefix={prefix!r}) under {cat_img_dir}")


def load_realiad_category(
    cat_img_dir: Path,
    jsons_dir: Path,
    category: str,
    *,
    mask_size: tuple[int, int] = (256, 256),
) -> ClassSplit:
    """Load official all-5-view train/test split for one Real-IAD category."""
    json_path = _find_json_file(jsons_dir, category)
    if json_path is None:
        raise FileNotFoundError(f"Real-IAD split JSON not found for {category!r} in {jsons_dir}")

    meta_doc = json.loads(json_path.read_text(encoding="utf-8"))
    meta = meta_doc.get("meta", {})
    prefix = str(meta.get("prefix", ""))
    normal_class = str(meta.get("normal_class", "OK"))

    train_entries = meta_doc.get("train", [])
    test_entries = meta_doc.get("test", [])
    if not train_entries or not test_entries:
        raise ValueError(f"Empty Real-IAD split in {json_path}: train={len(train_entries)}, test={len(test_entries)}")

    train_paths: list[Path] = []
    for item in train_entries:
        anom_cls = str(item.get("anomaly_class", normal_class))
        if anom_cls == normal_class:
            train_paths.append(_resolve_entry_path(cat_img_dir, str(item["image_path"]), prefix))

    test_paths: list[Path] = []
    labels: list[int] = []
    masks: list[np.ndarray] = []
    h, w = int(mask_size[0]), int(mask_size[1])

    for item in test_entries:
        img_p = _resolve_entry_path(cat_img_dir, str(item["image_path"]), prefix)
        anom_cls = str(item.get("anomaly_class", normal_class))
        mask_rel = item.get("mask_path")
        test_paths.append(img_p)
        if anom_cls == normal_class or not mask_rel:
            is_anom = 0 if anom_cls == normal_class else 1
            labels.append(is_anom)
            masks.append(np.zeros((h, w), dtype=bool))
        else:
            labels.append(1)
            mask_p = _resolve_entry_path(cat_img_dir, str(mask_rel), prefix)
            masks.append(resize_mask_full_frame(mask_p, mask_size))

    return ClassSplit(
        dataset="realiad",
        category=category,
        train_paths=train_paths,
        test_paths=test_paths,
        labels=np.asarray(labels, dtype=np.int64),
        masks=np.stack(masks, axis=0),
    )
