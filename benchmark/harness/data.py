"""One split definition per dataset, shared by every method.

- mvtec_ad : official train/good vs test.
- visa     : official one-class split `split_csv/1cls.csv`.
- realiad  : MAIN blind benchmark. One model per class, every image of the 5 cameras scored independently (36 465 train / 114 585 test in total).
  This is what Dinomaly, INP-Former, RAD and ADiT load (realiad_jsons/ unfiltered); ProCon calls it "single-view" but documents the same sizes.
- realiad_c1 : top camera only, the "single-view Real-IAD" of the dataset paper (Sec. 5.1) and of LocalSubspaceAD. About 5x cheaper.
  Numbers of the two protocols must never be put in one column.
The test set is never handed to a method's `fit`; methods that need validation data must carve it out of `train`.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .paths import MVTEC, REALIAD, VISA

REALIAD_CLASSES = ("audiojack bottle_cap button_battery end_cap eraser fire_hood mint mounts pcb phone_battery plastic_nut plastic_plug "
                   "porcelain_doll regulator rolled_strip_base sim_card_set switch tape terminalblock toothbrush toy toy_brick transistor1 "
                   "u_block usb usb_adaptor vcpill wooden_beads woodstick zipper").split()
MVTEC_CLASSES = "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()
VISA_CLASSES = "candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum".split()
CLASSES = {"mvtec_ad": MVTEC_CLASSES, "visa": VISA_CLASSES, "realiad": REALIAD_CLASSES, "realiad_c1": REALIAD_CLASSES}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class Split:
    dataset: str
    cls: str
    train: list[Path]
    test: list[Path]
    labels: np.ndarray              # 0 normal, 1 anomalous
    mask_paths: list[Path | None]   # None for normal images
    root: Path

    def digest(self) -> str:
        """Order-sensitive digest of the split, stored with every result so runs can be proven to share one split."""
        rel = lambda p: Path(p).relative_to(self.root).as_posix()  # noqa: E731
        s = json.dumps([self.dataset, self.cls, [rel(p) for p in self.train], [rel(p) for p in self.test], self.labels.tolist()])
        return hashlib.sha256(s.encode()).hexdigest()


def _images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def _mvtec(cls: str, root: Path) -> Split:
    base = root / cls
    test, labels, masks = [], [], []
    for d in sorted(p for p in (base / "test").iterdir() if p.is_dir()):
        for p in _images(d):
            test.append(p)
            labels.append(int(d.name != "good"))
            masks.append(None if d.name == "good" else base / "ground_truth" / d.name / f"{p.stem}_mask.png")
    return Split("mvtec_ad", cls, _images(base / "train" / "good"), test, np.array(labels), masks, root)


def _visa(cls: str, root: Path) -> Split:
    train, test, labels, masks = [], [], [], []
    with open(root / "split_csv" / "1cls.csv", newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["object"] == cls), key=lambda r: r["image"])
    for r in rows:
        p = root / r["image"]
        if r["split"] == "train":
            assert r["label"] == "normal"
            train.append(p)
        else:
            test.append(p)
            labels.append(int(r["label"] != "normal"))
            masks.append(root / r["mask"] if r["label"] != "normal" else None)
    return Split("visa", cls, train, test, np.array(labels), masks, root)


def realiad_json(cls: str, root: Path, views: str = "all") -> Path:
    """c1: the official single-view JSON if shipped, else the multi-view one filtered to camera C1. all: the multi-view JSON."""
    for name in ("realiad_jsons_sv", "realiad_jsons") if views == "c1" else ("realiad_jsons",):
        hits = sorted(root.rglob(f"{name}/{cls}.json"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No Real-IAD split JSON for {cls} under {root}; run scripts/prepare_realiad.py")


def _realiad(cls: str, root: Path, views: str = "all") -> Split:
    js = json.loads(realiad_json(cls, root, views).read_text(encoding="utf-8"))
    base = root / "realiad_1024" / cls
    keep = lambda s: views == "all" or "_C1_" in Path(s["image_path"]).name  # noqa: E731
    rows = {ph: sorted((s for s in js[ph] if keep(s)), key=lambda s: s["image_path"]) for ph in ("train", "test")}
    assert rows["train"] and rows["test"], f"Real-IAD {cls}: no samples found"
    assert all(s["anomaly_class"] == "OK" for s in rows["train"]), "anomalous image in the UIAD training split"
    labels = np.array([int(s["anomaly_class"] != "OK") for s in rows["test"]])
    masks = [base / s["mask_path"] if y and s.get("mask_path") else None for s, y in zip(rows["test"], labels)]
    return Split("realiad" if views == "all" else "realiad_c1", cls, [base / s["image_path"] for s in rows["train"]], [base / s["image_path"] for s in rows["test"]], labels, masks, root)


def load_split(dataset: str, cls: str, root: Path | None = None) -> Split:
    fn, default = {"mvtec_ad": (_mvtec, MVTEC), "visa": (_visa, VISA), "realiad": (_realiad, REALIAD),
                   "realiad_c1": (lambda c, r: _realiad(c, r, "c1"), REALIAD)}[dataset]
    sp = fn(cls, Path(root) if root else default)
    assert not set(sp.train) & set(sp.test), "train/test overlap"
    missing = [p for p in [*sp.train, *sp.test, *[m for m in sp.mask_paths if m]] if not p.exists()]
    assert not missing, f"{len(missing)} files missing, e.g. {missing[0]}"
    return sp


def load_masks(sp: Split, size: int = 256, crop: float = 1.0) -> np.ndarray:
    """Ground truth at size x size. crop<1 reproduces papers that resize to size/crop and centre-crop (0.875 = 448->392)."""
    out = np.zeros((len(sp.test), size, size), dtype=bool)
    big = round(size / crop)
    o = (big - size) // 2
    for i, m in enumerate(sp.mask_paths):
        if m is not None:
            with Image.open(m) as im:
                a = np.asarray(im.convert("L") if im.mode not in ("L", "1", "P", "I") else im)
            a = Image.fromarray((a > 0).astype(np.uint8)).resize((big, big), Image.NEAREST)
            out[i] = np.asarray(a)[o:o + size, o:o + size] > 0
    return out
