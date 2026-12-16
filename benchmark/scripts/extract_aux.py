"""Unpack the auxiliary archives fetched by download_weights.py. Re-runnable. tarfile's "data" filter rejects paths outside the target folder."""
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
for arc, out, probe in [("data/dtd/dtd-r1.0.1.tar.gz", "data/dtd", "data/dtd/dtd/images"),
                        ("data/imagenette/imagenette2.tgz", "data/imagenette", "data/imagenette/imagenette2/train")]:
    if not (ROOT / f"{out}/.done").exists():
        with tarfile.open(ROOT / arc) as t:
            t.extractall(ROOT / out, filter="data")
        (ROOT / f"{out}/.done").touch()
    print(probe, sum(1 for p in (ROOT / probe).rglob("*") if p.is_file()))
t = ROOT / "weights" / "pre_trained"
with zipfile.ZipFile(ROOT / "weights/efficientad_pretrained_weights.zip") as z:
    for n in z.namelist():
        assert (t / n).resolve().is_relative_to(t.resolve()), n
    z.extractall(t)
print([p.name for p in (t / "efficientad_pretrained_weights").iterdir()])
