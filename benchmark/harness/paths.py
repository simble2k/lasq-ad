"""Paths and offline cache locations. Import this before torch/timm/huggingface_hub.
Every location can be redirected with a BENCH_* environment variable (used on Colab)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _p(var, default):
    return Path(os.environ.get(var) or default)


TEST = ROOT.parent
THIRD = _p("BENCH_THIRD", ROOT / "third_party")
WEIGHTS = _p("BENCH_WEIGHTS", ROOT / "weights")
TEAM = _p("BENCH_TEAM", TEST / "sc203-subspace-compression")          # read-only: the team's locked code
MVTEC = _p("BENCH_MVTEC", TEST / "cg-mix-experiment" / "data" / "mvtec_ad")
VISA = _p("BENCH_VISA", TEST / "sota-competitors-benchmark" / "data" / "visa" / "raw")
REALIAD = _p("BENCH_REALIAD", ROOT / "data" / "realiad")
RUNS = _p("BENCH_RUNS", ROOT / "results" / "runs")
IMAGENETTE = ROOT / "data" / "imagenette" / "imagenette2"
DTD = ROOT / "data" / "dtd" / "dtd" / "images"

os.environ["HF_HOME"] = str(WEIGHTS / "hf")
os.environ["TORCH_HOME"] = str(WEIGHTS / "torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONUTF8", "1")
