"""Everything the code imports from the team must be inside the package sent to other people (only sc203_bplus is)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_only_bundled_team_code_is_imported():
    for f in [*(ROOT / "harness").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        found = set(re.findall(r"^\s*(?:from|import)\s+(sc203_\w+)", f.read_text(encoding="utf-8"), re.M))
        assert found <= {"sc203_bplus"}, (f.name, found)
