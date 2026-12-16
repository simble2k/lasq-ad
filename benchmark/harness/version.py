"""Fingerprint of everything that can change a number: code, protocol, pinned repositories and weights."""
import hashlib

from .paths import ROOT


def code_hashes():
    files = [*sorted((ROOT / "harness").rglob("*.py")), ROOT / "PROTOCOL.md", ROOT / "third_party.lock.json", ROOT / "weights.lock.json"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}


def code_id():
    return hashlib.sha256("".join(f"{k}{v}" for k, v in sorted(code_hashes().items())).encode()).hexdigest()[:12]
