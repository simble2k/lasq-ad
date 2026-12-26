"""Copy the selected result files from the original repository (one-off, maintainer tool).

    python tools/collect_data.py --source <checkout of sc203-subspace-compression>

Files are read from the Git object store at commit 83e9a29 (``git show``), not
from a working tree whose line endings depend on core.autocrlf. The experiment
CSVs were written with CRLF rows and Git stores them with LF; for every file
listed in one of the three original MANIFEST.csv files the byte form whose
SHA-256 matches that MANIFEST is restored, so the hashes can be re-checked.
Writes data/<topic>/<original file name> and data/MANIFEST.csv.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess

COMMIT = "83e9a29cca2013c86443b12bdd2ee5ac2d2b787d"
RES = "sc203_bplus/results/"
S7 = RES + "stage7_v3_optim/"
S8 = RES + "stage8_paper_closure/"

# topic -> list of paths relative to sc203_bplus/results/
SELECTION: dict[str, list[str]] = {
    "dev27": [
        "stage8_paper_closure/session1_table8_dev27/stage8_table8_dev27.csv",
        "stage8_paper_closure/session1_table8_dev27/stage8_dev27_bootstrap.json",
        "stage8_paper_closure/session1_table8_dev27/stage8_dev27_class_stats.json",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_dev27_rp_pca_tight.csv",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_dev27_rp_pca_bootstrap.json",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_dev27_rp_pca_class_stats.json",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_dev27_summary.json",
        "stage1_h1_h2.csv",
        "stage1_h4_codecs.csv",
        "stage1_bootstrap_verdicts.json",
        "stage1_bootstrap_verdicts_v2_fixed.json",
        "stage7_v3_optim/dev27/stage7_dev27_per_cat.csv",
        "stage7_v3_optim/dev27/stage7_dev27_bootstrap.json",
        "stage7_v3_optim/dev27/stage7_dev27_decision.json",
    ],
    "mechanism": [
        "stage6_v3_geometry/stage6_main_table_rotation.csv",
        "stage6_v3_geometry/stage6_m1_rotation_per_cat.csv",
        "stage6_v3_geometry/stage6_bootstrap_verdicts.json",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_s2_mechanism_dev27.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_postqr_leakage_dev27.csv",
        "posthoc_qr_ablation.csv",
        "posthoc_ad2_mechanism.csv",
    ],
    "holdouts": [
        "stage4_mpdd.csv",
        "stage4_loco.csv",
        "stage4_ad2_public.csv",
        "stage4_btad.csv",
        "stage4_blind_bootstrap_verdicts.json",
        "stage7_v3_optim/postlock/stage7_postlock_per_cat.csv",
        "stage7_v3_optim/postlock/stage7_postlock_bootstrap.json",
    ],
    "external": [
        "stage8_paper_closure/session3_blind_and_external/external_frozen_table8/stage8_external_frozen_table8.csv",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_external_patch.csv",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_external_small_aupro_bootstrap.json",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_external_summary.json",
        "stage8_paper_closure/session3_blind_and_external/kolektorsdd2_prelocked/kolektorsdd2_results.csv",
        "stage8_paper_closure/session3_blind_and_external/kolektorsdd2_prelocked/kolektorsdd2_bootstrap.json",
        "stage8_paper_closure/session3_blind_and_external/kolektorsdd2_prelocked/kolektor_pre_inference_lock.json",
        "stage8_paper_closure/session3_blind_and_external/kolektorsdd2_prelocked/kolektor_post_inference_lock.json",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_kolektor_rp_pca_tight.csv",
        "stage8_paper_closure/session5_stage8c_patch/stage8c_kolektor_rp_pca_bootstrap.json",
        "stage8_paper_closure/session4_mvtec_ff_viz_profile/mvtec_fullframe_results.csv",
    ],
    "ad2_private": [
        "stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/mvtec_ad2_private_leaderboard_comparison.csv",
        "stage4_ad2_private_leaderboard_bplus_256k.json",
        "stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/stage8_ad2_private_leaderboard_s2_64k.json",
        "stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/ad2_public_classf1_audit.json",
    ],
    "efficiency": [
        "stage3_l4_profile.csv",
        "stage8_paper_closure/session4_mvtec_ff_viz_profile/stage8_multiclass_gpu_cpu_profile.csv",
        "stage8_paper_closure/session4_mvtec_ff_viz_profile/stage8_multi_sku_footprint.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_entropy_coding_dev27.csv",
    ],
    "robustness": [
        "stage3_s14.csv",
        "stage3_nbuild.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_s2_dinov2_s14_dev27.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_nbuild_s2_dev27.csv",
        "stage8_paper_closure/session2_cross_family_and_blocks/cross_family_dev27/stage8b_wrn50_dev27.csv",
        "stage8_paper_closure/session2_cross_family_and_blocks/cross_family_dev27/stage8b_wrn50_bootstrap.json",
        "stage8_paper_closure/session2_cross_family_and_blocks/cross_family_dev27/stage8b_clip_b16_dev27.csv",
        "stage8_paper_closure/session2_cross_family_and_blocks/cross_family_dev27/stage8b_clip_b16_bootstrap.json",
        "stage8_paper_closure/session2_cross_family_and_blocks/cross_family_dev27/stage8b_cross_family_summary.json",
        "stage8_paper_closure/session2_cross_family_and_blocks/dino_blocks_dev27/stage8b_dino_blocks_dev27.csv",
        "stage8_paper_closure/session2_cross_family_and_blocks/dino_blocks_dev27/stage8b_dino_blocks_summary.json",
    ],
    "protocol": [
        "protocol_v3.json",
        "stage4_lock_manifest.json",
        "stage7_v3_optim/stage7_lock_v2_manifest.json",
        "stage7_v3_optim/stage7_lock_v2_manifest.json.sha256",
        "stage8_paper_closure/session3_blind_and_external/stage8_blind_lock_manifest.json",
        "stage8_paper_closure/session3_blind_and_external/mvtec_ad2_private_s2/ad2_private_s2_submission_manifest.json",
        "stage4_ad2_submissions_sha256.json",
    ],
    "ablation": [
        "stage2_v3_ablation_M0_M5.csv",
        "stage2_dev_blocks5to9_matched.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_gamma_sweep_dev27.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_actorder_dev27.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_tau_sweep_dev27.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_res392_518_dev27.csv",
        "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_micro_controls_dev27.csv",
        "stage6_v3_geometry/stage6_m3_allocation_per_cat.csv",
        "stage6_v3_geometry/stage6_supp_table_allocation.csv",
    ],
}
SELECTION["mechanism"] += [
    "stage6_v3_geometry/stage6_m1_top_vs_minor_int4_full.csv",
    "stage6_v3_geometry/stage6_m2_truncation_fp32_per_cat.csv",
    "stage6_v3_geometry/stage6_m2_leakage_per_cat.csv",
    "stage6_v3_geometry/stage6_parity_check.json",
    "posthoc_ad2_pr_bins.csv",
    "posthoc_fidelity_bootstrap_256k.json",
    "stage8_paper_closure/session2_s2_mechanism_dev27/stage8_ad2_128k_fp32_control.csv",
]
SELECTION["external"] += ["stage8_paper_closure/session4_mvtec_ff_viz_profile/mvtec_center_crop_gt_loss_audit.csv"]
SELECTION["robustness"] += [
    "stage8_paper_closure/session2_cross_family_and_blocks/dino_blocks_dev27/stage8b_dino_blocks_bootstrap.json",
]

# Stage 9 results exist only on the team Google Drive (SC203_FINAL_MODEL/12_stage9_dplo), with no
# SHA-256 manifest. They were downloaded once with the Drive connector; this script only checks their
# size against the Drive metadata and records the hash. path -> (Drive file id, Drive folder, bytes)
DRIVE_ROOT = "SC203_FINAL_MODEL/12_stage9_dplo"
DRIVE_FILES: dict[str, tuple[str, str, int]] = {
    "stage9/stage9_0_ceiling_dev27.csv": ("1jADswo4zY7mswK63jmNdy_sSXs5Ot6oX", "stage9_0_ceiling", 191440),
    "stage9/stage9_0_headroom_summary.json": ("1nQlzXAWBaSj4oGOnA4Jbmjih_pGO7Fl9", "stage9_0_ceiling", 2297),
    "stage9/stage9b_pilot_summary.csv": ("1XiEPysiXHKxbYrUn5rI0RK7vA4AaQJPZ", "stage9b_pilot", 9681),
    "stage9/stage9b_pilot_ablation.csv": ("1sGWoz12-juznmTxu_SXRYHToZw1GHmcD", "stage9b_pilot", 313700),
    "stage9/stage9_pilot_lock.json": ("1u6XXMYDNYb-tAlHmQdWQ_TkeqpZ73lcR", "stage9b_pilot", 1443),
    "stage9/stage9c_cross_family_dev27.csv": ("1ncLbQVi-j4eMtVyXkyAkAYrp94srD0NH", "stage9c_cross_family", 177483),
    "stage9/stage9c_low_nbuild_stress.csv": ("1lX-Pp2UpSEimZfJG1WPIi-VFJcQzw6fN", "stage9c_cross_family", 53375),
}


def git_show(source: Path, path: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(source), "show", f"{COMMIT}:{path}"], check=True, capture_output=True
    ).stdout


def original_manifest_hashes(source: Path) -> dict[str, str]:
    """results-relative path -> sha256 from the three original MANIFEST.csv files."""
    out: dict[str, str] = {}
    for mpath, prefix, col in (
        (RES + "MANIFEST.csv", "", "local_path"),
        (S7 + "MANIFEST.csv", "stage7_v3_optim/", "rel_path"),
        (S8 + "MANIFEST.csv", "stage8_paper_closure/", "rel_path"),
    ):
        text = git_show(source, mpath).decode("utf-8")
        for row in csv.DictReader(io.StringIO(text)):
            out[prefix + row[col]] = row["sha256"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    data = repo / "data"
    manifest = original_manifest_hashes(args.source)
    rows = []
    for topic, paths in SELECTION.items():
        for rel in paths:
            blob = git_show(args.source, RES + rel)
            orig = manifest.get(rel, "")
            # CSVs were written by Python's csv module (CRLF rows) and normalised to LF by Git;
            # restore whichever byte form the original MANIFEST hashed.
            eol = "lf"
            if orig and sha256(blob).hexdigest() != orig:
                crlf = blob.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                if sha256(crlf).hexdigest() != orig:
                    raise SystemExit(f"SHA-256 mismatch vs original MANIFEST for {rel}")
                blob, eol = crlf, "crlf"
            dest = data / topic / Path(rel).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
            digest = sha256(blob).hexdigest()
            rows.append({
                "path": dest.relative_to(repo).as_posix(),
                "source": f"git:{COMMIT[:7]}",
                "source_path": RES + rel,
                "sha256": digest,
                "bytes": len(blob),
                "in_original_manifest": "yes" if orig else "no",
                "line_endings": eol,
            })
    for rel, (drive_id, folder, size) in DRIVE_FILES.items():
        p = data / rel
        if not p.exists():
            raise SystemExit(f"missing {p}: download Drive file {drive_id} first")
        blob = p.read_bytes()
        if len(blob) != size:
            raise SystemExit(f"{rel}: {len(blob)} bytes on disk but {size} on Drive")
        rows.append({
            "path": p.relative_to(repo).as_posix(),
            "source": f"drive:{drive_id}",
            "source_path": f"{DRIVE_ROOT}/{folder}/{p.name}",
            "sha256": sha256(blob).hexdigest(),
            "bytes": len(blob),
            "in_original_manifest": "no (no Drive manifest)",
            "line_endings": "crlf" if b"\r\n" in blob else "lf",
        })
    # Preserve any rows for newer tracks (100%-train, SOTA low-mem, SubspaceAD-G, follow-ups)
    # already recorded in data/MANIFEST.csv outside this original 90-file extractor.
    manifest_path = data / "MANIFEST.csv"
    seen_paths = {r["path"] for r in rows}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8", newline="") as fh:
            for existing in csv.DictReader(fh):
                if existing["path"] not in seen_paths:
                    rows.append(existing)
    with open(manifest_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n_listed = sum(r["in_original_manifest"] == "yes" for r in rows)
    print(f"{len(rows)} files ({sum(r['bytes'] for r in rows) / 1e6:.2f} MB); "
          f"{n_listed} verified against the original MANIFESTs, {len(DRIVE_FILES)} from Drive (size-checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
