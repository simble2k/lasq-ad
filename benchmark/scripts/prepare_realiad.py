"""Download Real-IAD (1024 px version) class by class and keep only what the one-class protocol needs.

BEFORE RUNNING (must be done by the account owner, in a browser):
  1. open https://huggingface.co/datasets/Real-IAD/Real-IAD, log in, read and accept the conditions (CC BY-NC-SA 4.0, contact details are shared
     with the dataset authors);
  2. run `hf auth login` in a terminal of this environment and paste a READ token there.
Then:
  python scripts/prepare_realiad.py --dry-run            # show sizes, download nothing
  python scripts/prepare_realiad.py                      # all 30 classes, resumable
  python scripts/prepare_realiad.py --classes audiojack  # one class
Each class zip is deleted after the images and masks listed in the official JSON were extracted and checked.
"""
import argparse
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import paths  # noqa: E402,F401  (cache dirs)
from harness.data import REALIAD_CLASSES, load_split, realiad_json  # noqa: E402

REPO = "Real-IAD/Real-IAD"
OUT = paths.REALIAD


def wanted(cls: str, views: str) -> set[str]:
    js = json.loads(realiad_json(cls, OUT, views).read_text(encoding="utf-8"))
    w = set()
    for ph in ("train", "test"):
        for s in js[ph]:
            if views == "all" or "_C1_" in Path(s["image_path"]).name:
                w.add(s["image_path"])
                if s.get("mask_path"):
                    w.add(s["mask_path"])
    return w


def extract(zp: Path, cls: str, views: str = "all") -> int:
    """Members may or may not carry a `realiad_1024/` or `<cls>/` prefix; match on the path below the class folder. Safe against path traversal."""
    need = wanted(cls, views)
    base = OUT / "realiad_1024" / cls
    got = set()
    with zipfile.ZipFile(zp) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            n = i.filename.replace("\\", "/")
            rel = n.split(f"{cls}/", 1)[1] if f"{cls}/" in n and n not in need else n
            if rel in need:
                dst = base / rel
                assert base.resolve() in dst.resolve().parents, f"unsafe path {n}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
                got.add(rel)
    miss = need - got
    if miss:
        raise SystemExit(f"{cls}: {len(miss)} of {len(need)} files not in the zip, e.g. {sorted(miss)[0]}")
    return len(got)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--classes", nargs="*", default=REALIAD_CLASSES)
    a.add_argument("--views", choices=["all", "c1"], default="all", help="all = 5 cameras (main protocol, ~54 GB); c1 = top camera only")
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--keep-zip", action="store_true")
    a = a.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    files = {s.rfilename: s.size or 0 for s in HfApi().dataset_info(REPO, files_metadata=True).siblings}
    zips = {c: next((f for f in files if f.startswith("realiad_1024/") and Path(f).stem == c), None) for c in a.classes}
    assert all(zips.values()), f"not found in repo: {[c for c, f in zips.items() if not f]}"
    disk_probe = OUT if OUT.exists() else ROOT
    free = shutil.disk_usage(disk_probe).free / 2**30
    print(f"{len(zips)} classes, download {sum(files[f] for f in zips.values()) / 2**30:.1f} GiB in total (largest zip {max(files[f] for f in zips.values()) / 2**30:.1f} GiB), free disk {free:.0f} GiB")
    if a.dry_run:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_zip"
    if not list(OUT.rglob("realiad_jsons*/*.json")):
        j = hf_hub_download(REPO, "realiad_jsons.zip", repo_type="dataset", local_dir=tmp)
        with zipfile.ZipFile(io.BytesIO(Path(j).read_bytes())) as z:
            for n in z.namelist():
                assert (OUT / n).resolve().is_relative_to(OUT.resolve())
            z.extractall(OUT)
    ds = "realiad" if a.views == "all" else "realiad_c1"
    tot = [0, 0, 0]
    for c, f in zips.items():
        try:
            sp = load_split(ds, c)
            tot = [a0 + b0 for a0, b0 in zip(tot, (len(sp.train), len(sp.test), int(sp.labels.sum())))]
            print(c, "already complete")
            continue
        except (AssertionError, FileNotFoundError):
            pass
        assert shutil.disk_usage(OUT).free > 2.2 * files[f] + 5 * 2**30, "not enough free disk for this class"
        z = Path(hf_hub_download(REPO, f, repo_type="dataset", local_dir=tmp))
        n = extract(z, c, a.views)
        if not a.keep_zip:
            z.unlink()
        sp = load_split(ds, c)
        print(f"{c}: {n} files, train {len(sp.train)}, test {len(sp.test)} ({int(sp.labels.sum())} anomalous), split {sp.digest()[:12]}", flush=True)
        tot = [a0 + b0 for a0, b0 in zip(tot, (len(sp.train), len(sp.test), int(sp.labels.sum())))]
    print("total train / test / anomalous:", tot)
    if ds == "realiad" and len(zips) == 30:                 # counts stated in the Dinomaly paper (arXiv 2405.14325, Sec. 4.1)
        assert tot == [36465, 114585, 51329], "split differs from the one used in the literature"


if __name__ == "__main__":
    main()
