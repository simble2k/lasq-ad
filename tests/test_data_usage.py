"""Every file in data/ feeds at least one generated table, unless it is listed as provenance-only."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts import build_results  # noqa: E402
from scripts.tables_extra import PROVENANCE_ONLY  # noqa: E402


def test_every_data_file_is_used_or_declared_provenance(tmp_path):
    build_results.FILES_READ.clear()
    build_results.build(tmp_path, figures=False)
    with open(REPO / "data" / "MANIFEST.csv", encoding="utf-8", newline="") as fh:
        listed = {r["path"].removeprefix("data/") for r in csv.DictReader(fh)}
    unused = listed - build_results.FILES_READ - PROVENANCE_ONLY
    assert not unused, f"data files not used by any table: {sorted(unused)}"
    assert PROVENANCE_ONLY <= listed, "PROVENANCE_ONLY names a file that is not in data/"
