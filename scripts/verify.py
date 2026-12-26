"""One-command integrity check for the presentation repository.

    python scripts/verify.py

Gates:
  1. data      every file in data/ is listed in data/MANIFEST.csv with the right SHA-256 and size
  2. names     every legacy label in data/ maps to a technique-chain name (or is explicitly excluded)
  3. outputs   results/ and NAMING.md are exactly what the generators produce from data/
  4. links     every relative link in the Markdown files points to an existing file
  5. legacy    presentation tables and docs use only the new names (old codes only where a mapping is shown)
  6. numbers   every 2-decimal number quoted in README/docs appears in a generated table
"""

from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lasq_ad.naming import EXCLUDED_ARMS, UnknownLegacyName, parse_legacy  # noqa: E402

LEGACY_TOKENS = re.compile(r"(?<![\w-])(B\+|S1|S2|S3|C0|C1|Raw4|v3|Bplus\w*|top_fp16\w*|SC203-INT[48]\w*|SC203 B\+)(?![\w-])")
DOCS_WITH_OLD_NAMES_ALLOWED = {"NAMING.md", "docs/PROVENANCE.md", "data/README.md",
                               "benchmark/PROTOCOL.md", "benchmark/addons/README.md"}  # frozen protocol (part of the code id) and its deviation log
README_MAPPING_LINES = ("| **Comp-INT8**", "| **Comp-LDCT-GPTQ4**", "> \"v3\"")
PROTOCOL_CONSTANTS = {"0.99", "0.01", "0.50", "0.05", "0.20", "0.40", "0.60", "0.95", "1.00"}


def gate_data() -> list[str]:
    errs = []
    with open(REPO / "data" / "MANIFEST.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    listed = set()
    for r in rows:
        p = REPO / r["path"]
        listed.add(p.resolve())
        if not p.exists():
            errs.append(f"missing data file {r['path']}")
            continue
        b = p.read_bytes()
        if sha256(b).hexdigest() != r["sha256"] or len(b) != int(r["bytes"]):
            errs.append(f"hash/size mismatch: {r['path']}")
    for p in (REPO / "data").rglob("*"):
        if p.is_file() and p.name not in ("MANIFEST.csv", "README.md") and p.resolve() not in listed:
            errs.append(f"unlisted file in data/: {p.relative_to(REPO)}")
    return errs


def gate_names() -> list[str]:
    errs = set()
    for p in (REPO / "data").rglob("*.csv"):
        if p.name == "MANIFEST.csv":
            continue
        with open(p, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        col = next((c for c in ("arm", "model", "tag", "variant") if rows and c in rows[0]), None)
        for r in rows if col else []:
            if r[col] in EXCLUDED_ARMS:
                continue
            try:
                parse_legacy(r[col], backbone=r.get("backbone") or None, side=r.get("side") or None)
            except UnknownLegacyName:
                errs.add(f"unmapped label {r[col]!r} in {p.relative_to(REPO)}")
    return sorted(errs)


def gate_outputs() -> list[str]:
    errs = []
    for cmd in (["scripts/build_results.py", "--check"], ["scripts/make_naming_doc.py", "--check"]):
        r = subprocess.run([sys.executable, str(REPO / cmd[0]), *cmd[1:]], capture_output=True, text=True, cwd=REPO)
        if r.returncode != 0:
            errs.append(f"{cmd[0]} --check failed:\n{r.stdout}{r.stderr}")
    return errs


def _markdown_files() -> list[Path]:
    return [p for p in REPO.rglob("*.md") if ".venv" not in p.parts and ".git" not in p.parts]


def gate_links() -> list[str]:
    errs = []
    link = re.compile(r"\]\(([^)\s]+)\)")
    for md in _markdown_files():
        for target in link.findall(md.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            path = target.split("#", 1)[0]
            if path and not (md.parent / path).exists():
                errs.append(f"broken link in {md.relative_to(REPO)}: {target}")
    return errs


def gate_legacy() -> list[str]:
    errs = []
    for md in _markdown_files():
        rel = md.relative_to(REPO).as_posix()
        if rel in DOCS_WITH_OLD_NAMES_ALLOWED:
            continue
        for i, line in enumerate(md.read_text(encoding="utf-8").splitlines(), 1):
            if rel == "README.md" and line.startswith(README_MAPPING_LINES):
                continue
            code_free = re.sub(r"`[^`]*\.(csv|json|py)`", "", line)  # file names may contain old codes
            m = LEGACY_TOKENS.search(code_free)
            if m:
                errs.append(f"old name {m.group(0)!r} in {rel}:{i}")
    for p in (REPO / "results" / "tables").glob("*.csv"):
        header = p.read_text(encoding="utf-8").splitlines()[0]
        if LEGACY_TOKENS.search(header):
            errs.append(f"old name in the header of {p.relative_to(REPO)}")
    return errs


def gate_numbers() -> list[str]:
    known: set[str] = set()
    num = re.compile(r"-?\d[\d,]*\.\d+")
    for p in (REPO / "results" / "tables").glob("*.*"):
        for tok in num.findall(p.read_text(encoding="utf-8")):
            try:
                known.add(f"{abs(float(tok.replace(',', ''))):.2f}")
            except ValueError:
                pass
    errs = []
    two_dec = re.compile(r"(?<![\w.])\d[\d,]*\.\d{2}(?![\d])")
    for rel in ("README.md", "docs/RESULTS.md", "docs/METHOD.md"):
        text = (REPO / rel).read_text(encoding="utf-8")
        for tok in two_dec.findall(text):
            val = f"{float(tok.replace(',', '')):.2f}"
            if val not in known and val not in PROTOCOL_CONSTANTS:
                errs.append(f"{rel}: number {tok} not found in results/tables/")
    return errs


def main() -> int:
    gates = [("data", gate_data), ("names", gate_names), ("outputs", gate_outputs), ("links", gate_links),
             ("legacy", gate_legacy), ("numbers", gate_numbers)]
    failed = 0
    for name, fn in gates:
        errs = fn()
        print(f"[{'PASS' if not errs else 'FAIL'}] {name}")
        for e in errs[:20]:
            print(f"    {e}")
        failed += bool(errs)
    print("ALL GATES PASS" if not failed else f"{failed} gate(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
