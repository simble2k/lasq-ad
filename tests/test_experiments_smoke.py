"""Fast synthetic CPU smoke tests for the unified experiments/ package."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pytest
import torch

from experiments import (
    benchmark_latency_vram,
    benchmark_table8_unified_systems,
    run_subspacead_g,
    run_subspacead_g_dev27,
    run_subspacead_g_realiad,
)


def test_unified_subspacead_g_realiad_smoke(tmp_path):
    rc = run_subspacead_g_realiad.main(["--smoke-test", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "realiad_subspacead_g_summary.md").is_file()
    assert (tmp_path / "realiad_subspacead_g_contrasts.csv").is_file()
    with open(tmp_path / "realiad_subspacead_g_per_class.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 24  # 2 synthetic classes x 12 arms
    assert None not in rows[0]


def test_unified_subspacead_g_cli_dev27_smoke(tmp_path):
    rc = run_subspacead_g.main(["--dataset", "dev27", "--smoke-test", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "dev27" / "subspacead_g_compression_summary.md").is_file()


def test_latency_vram_benchmark_smoke_and_rfc4180_csv(tmp_path):
    rc = benchmark_latency_vram.main(["--smoke-test", "--out-dir", str(tmp_path)])
    assert rc == 0
    # Verify RFC-4180 quoting when method names contain commas
    benchmark_latency_vram.write_outputs(
        tmp_path,
        [{
            "method": "Comp-LDCT-GPTQ4 @ 64 KiB (DINOv2-B, 392+784)",
            "shared_mib": 124.6, "per_class_kib": 64.0, "switch_p50_ms": 4.3, "switch_p95_ms": 4.5,
            "backbone_p50_ms": 60.4, "scoring_p50_ms": 1.3, "e2e_p50_ms": 61.8, "e2e_p95_ms": 62.9,
            "fps": 16.2, "peak_vram_mib": 225.2,
        }],
        {"gpu_name": "CPU", "n_timed": 10, "warmup": 2, "n_switch_reps": 5, "source": "synthetic"},
    )
    with open(tmp_path / "latency_vram_same_gpu.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["method"] == "Comp-LDCT-GPTQ4 @ 64 KiB (DINOv2-B, 392+784)"
    assert rows[0]["peak_vram_mib"] == "225.2"


def test_table8_clean_gpu_check_ignores_the_pytorch_workspace(monkeypatch):
    t8, cpu = benchmark_table8_unified_systems, torch.device("cpu")
    assert t8.gpu_workspace_mib(cpu) == 0.0
    monkeypatch.setattr(t8, "flush_gpu", lambda device: 8.12)
    t8.assert_clean_gpu(cpu, 8.12, "DINOv2-B")
    with pytest.raises(AssertionError, match="DINOv2-B"):
        t8.assert_clean_gpu(cpu, 0.0, "DINOv2-B")
