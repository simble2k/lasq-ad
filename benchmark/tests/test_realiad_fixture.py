"""Real-IAD needs the user's own access grant, so the loader and the extractor are checked on a synthetic fixture with the official JSON layout."""
import importlib.util, json, sys, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import harness.data as hd


def test_realiad(tmp_path, monkeypatch):
    cls = "audiojack"
    spec = importlib.util.spec_from_file_location("prep", ROOT / "scripts" / "prepare_realiad.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    monkeypatch.setattr(prep, "OUT", tmp_path)
    js, files = {"meta": {}, "train": [], "test": []}, {}
    rng = np.random.default_rng(0)
    for i in range(4):
        for cam in range(1, 6):
            ok = f"OK/S{i:04d}/{cls}_{i:04d}_OK_C{cam}_2023.jpg"
            ng = f"NG/AK/S{i:04d}/{cls}_{i:04d}_NG_AK_C{cam}_2023.jpg"
            js["train" if i < 3 else "test"].append({"category": cls, "anomaly_class": "OK", "image_path": ok, "mask_path": None})
            js["test"].append({"category": cls, "anomaly_class": "AK", "image_path": ng, "mask_path": ng.replace(".jpg", ".png")})
            files[ok] = files[ng] = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
            m = np.zeros((64, 64), np.uint8)
            m[10:20, 30:50] = 255
            files[ng.replace(".jpg", ".png")] = Image.fromarray(m)
    (tmp_path / "realiad_jsons").mkdir()
    (tmp_path / "realiad_jsons" / f"{cls}.json").write_text(json.dumps(js))
    zp = tmp_path / f"{cls}.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for n, im in files.items():
            p = tmp_path / ("x" + Path(n).suffix)
            im.save(p)
            z.write(p, f"{cls}/{n}")
    assert prep.extract(zp, cls, "c1") == 3 + 1 + 4 + 4
    sp = hd.load_split("realiad_c1", cls, tmp_path)
    assert (len(sp.train), len(sp.test), int(sp.labels.sum())) == (3, 5, 4)
    assert all("_C1_" in p.name for p in sp.train + sp.test)
    assert prep.extract(zp, cls) == 5 * 12
    al = hd.load_split("realiad", cls, tmp_path)
    assert (len(al.train), len(al.test), int(al.labels.sum())) == (15, 25, 20) and al.digest() != sp.digest()
    m = hd.load_masks(sp, 64)
    assert (m.reshape(5, -1).sum(1) == np.where(sp.labels == 1, 200, 0)).all()


def test_crop_matches_centre_crop(tmp_path):
    a = np.zeros((448, 448), np.uint8)
    a[28:420, 28:420] = 255                              # exactly the 392 centre crop
    Image.fromarray(a).save(tmp_path / "m.png")
    sp = hd.Split("x", "x", [], [tmp_path / "m.png"], np.array([1]), [tmp_path / "m.png"], tmp_path)
    assert hd.load_masks(sp, 392, 0.875).all() and not hd.load_masks(sp, 448, 1.0).all()
