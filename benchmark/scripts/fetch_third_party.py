"""Clone every baseline repository at the exact commit recorded in third_party.lock.json. Re-runnable."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.paths import THIRD  # noqa: E402

for name, r in json.loads((ROOT / "third_party.lock.json").read_text()).items():
    d = THIRD / name
    git = lambda *a: subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: B023,E731
    if not (d / ".git").exists():
        d.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("remote", "add", "origin", r["url"])
    try:
        ok = git("rev-parse", "HEAD") == r["commit"]
    except subprocess.CalledProcessError:
        ok = False
    if not ok:
        git("fetch", "-q", "--depth", "1", "origin", r["commit"])
        git("checkout", "-q", "FETCH_HEAD")
    assert git("rev-parse", "HEAD") == r["commit"]
    print("ok", name, r["commit"][:8], flush=True)
