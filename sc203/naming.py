"""Single source of truth for method names.

Every method is named by the chain of techniques it applies:

    <what is stored> - <rotation> - <quantizer><bits>

* What is stored
    ``Comp``  orthogonal complement of the tau = 0.99 PCA subspace of normal patches
              (the "minor" directions). Scoring uses ||Q^T (x - mu)||^2.
    ``PCA``   the principal ("top") PCA subspace. Scoring uses the residual
              ||(x - mu) - Q Q^T (x - mu)||^2. ``PCA-FP16`` is the uncompressed
              SubspaceAD-style reference.
    ``Adapt`` per scale, store whichever of PCA / Comp has fewer columns. On
              DINOv2 this always selects Comp (checked on every class), so the
              DINOv2 results are reported as ``Comp-*``; ``Adapt-*`` only appears
              for other backbones (WRN50, CLIP) where it sometimes selects PCA.
* Rotation applied to the basis before quantization
    ``LDCT``  orthonormal DCT-II along the feature axis D (left multiplication)
    ``DCT2D`` LDCT plus a DCT along the column axis (right multiplication)
    ``RDCT``  right DCT only;  ``Haar``: random orthogonal left rotation
    (no token) no rotation
* Quantizer
    ``INT8``  symmetric per-column INT8 with one FP16 scale per column
    ``RTN4``  symmetric per-column INT4 (codes -7..7), round-to-nearest
    ``Clip4`` INT4 RTN with a per-column MSE-optimal clipping scale
    ``GPTQ4`` INT4 with GPTQ error feedback, Hessian = build covariance
              (rotated into the same basis), act-order, damping gamma = 0.01
    ``FP16`` / ``FP32``  unquantized storage

All quantized banks are re-orthonormalised by a reduced QR at load time; the
suffix ``-noQR`` marks the control where that step is disabled.

Experiment attributes that are *not* part of the technique (byte budget, input
scales, backbone, DINOv2 blocks, hyper-parameter variants) are kept in separate
columns by :func:`parse_legacy`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable

DEFAULT_BACKBONE = "DINOv2-B/14-reg4"
DEFAULT_SCALES = "392+784"
DEFAULT_BLOCKS = "5-8"

ROLE_ORDER = ("ours", "ablation", "mechanism", "control", "baseline")
ROLE_LABEL = {
    "ours": "Proposed (ours)",
    "ablation": "Ablation of the proposed pipeline",
    "mechanism": "Stage 9 mechanism study (does not replace the proposed model)",
    "control": "Internal control / reference",
    "baseline": "Baseline on the same DINOv2 features",
}


@dataclass(frozen=True)
class Method:
    name: str
    role: str
    stores: str
    rotation: str
    quantizer: str
    bits: int | None
    summary: str
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_ours(self) -> bool:
        return self.role == "ours"

    @property
    def display(self) -> str:
        """Name with a star for the proposed method (used in tables)."""
        return f"{self.name} ★" if self.is_ours else self.name


def _m(name, role, stores, rotation, quantizer, bits, summary, *aliases) -> Method:
    return Method(name, role, stores, rotation, quantizer, bits, summary, tuple(aliases))


METHODS: tuple[Method, ...] = (
    # ---------------------------------------------------------------- proposed
    _m("Comp-LDCT-GPTQ4", "ours", "Comp", "LDCT", "GPTQ", 4,
       "PCA complement basis, left DCT, GPTQ INT4 with build-covariance Hessian, QR at load. Proposed model for 16-156 KiB.",
       "S2", "SC203-INT4", "SC203 S2 (GPTQ INT4)", "SC203_S2_64", "lock_v2: S2",
       "\"v3\" / \"v3 (ours)\" in the 10 Dec 2026 mentor slides"),
    # ---------------------------------------------------------------- ablations
    _m("Comp-LDCT-RTN4", "ablation", "Comp", "LDCT", "RTN", 4,
       "Same rotation as the proposed INT4 model but plain round-to-nearest (isolates the GPTQ gain).",
       "C1", "SC203-INT4-LeftRTN", "C1 left-DCT INT4", "\"v3-RTN\" in the mentor slides"),
    _m("Comp-DCT2D-RTN4", "ablation", "Comp", "DCT2D", "RTN", 4,
       "First INT4 codec of the project: 2D DCT + round-to-nearest.",
       "C0", "SC203 v3", "SC203-INT4-RTN", "v3 DCT-INT4", "adaptive-2D-DCT-INT4", "SC203 v3 C0 (2D-DCT INT4)"),
    _m("Comp-LDCT-Clip4", "ablation", "Comp", "LDCT", "Clip", 4,
       "Left DCT + per-column MSE-optimal clipping, round-to-nearest (isolates scale search from GPTQ).",
       "S1", "SC203-INT4-MSEClip", "S1 clip INT4"),
    _m("Comp-RTN4", "ablation", "Comp", "none", "RTN", 4,
       "No rotation, round-to-nearest INT4 (shows why the rotation is needed).",
       "Raw4", "Raw INT4 (minor)", "SC203-INT4-Raw"),
    _m("Comp-GPTQ4", "ablation", "Comp", "none", "GPTQ", 4,
       "GPTQ INT4 without any rotation."),
    _m("Comp-DCT2D-GPTQ4", "ablation", "Comp", "DCT2D", "GPTQ", 4,
       "GPTQ INT4 after a 2D DCT."),
    _m("Comp-RDCT-RTN4", "ablation", "Comp", "RDCT", "RTN", 4,
       "Right-only DCT (mixes columns, not features) + round-to-nearest; tests which axis matters."),
    _m("Comp-Haar-RTN4", "ablation", "Comp", "Haar", "RTN", 4,
       "Random Haar-orthogonal left rotation + round-to-nearest; shows any left rotation spreads outliers."),
    _m("Comp-Haar-GPTQ4", "ablation", "Comp", "Haar", "GPTQ", 4,
       "Random Haar-orthogonal left rotation + GPTQ 4-bit (3-seed rotation control vs. deterministic DCT-II)."),
    _m("Comp-Had256-GPTQ4", "ablation", "Comp", "Had256", "GPTQ", 4,
       "Block-diagonal 256x256 Walsh-Hadamard left rotation (I_3 x H_256 / 16) + GPTQ 4-bit."),
    _m("Comp-Had256-RTN4", "ablation", "Comp", "Had256", "RTN", 4,
       "Block-diagonal 256x256 Walsh-Hadamard left rotation + round-to-nearest 4-bit."),
    _m("Comp-LDCT-GPTQ3", "ablation", "Comp", "LDCT", "GPTQ", 3,
       "Left DCT + symmetric 3-bit GPTQ (-3..3, exact bit-packed byte cap)."),
    _m("Comp-LDCT-RTN3", "ablation", "Comp", "LDCT", "RTN", 3,
       "Left DCT + symmetric 3-bit round-to-nearest (-3..3, exact bit-packed byte cap)."),
    _m("Comp-LDCT-GPTQ2", "ablation", "Comp", "LDCT", "GPTQ", 2,
       "Left DCT + 2-bit mid-riser symmetric GPTQ ({-1.5, -0.5, +0.5, +1.5}, exact bit-packed byte cap)."),
    _m("Comp-LDCT-RTN2", "ablation", "Comp", "LDCT", "RTN", 2,
       "Left DCT + 2-bit mid-riser symmetric round-to-nearest (exact bit-packed byte cap)."),
    _m("Comp-LDCT-GPTQ4-EigW", "ablation", "Comp", "LDCT", "GPTQ", 4,
       "Proposed INT4 model with eigenvalue (Ledoit-Wolf) weighted complement scoring.",
       "Eigen-weighted minor", "SC203-INT4-WeightedLW", "A4"),
    # ---------------------------------------------------------------- Stage 9 mechanism study
    _m("Comp-LDCT-DPLO4", "mechanism", "Comp", "LDCT", "DPLO", 4,
       "Starts from the Comp-LDCT-GPTQ4 codes and moves individual INT4 codes to minimise the post-QR "
       "leakage objective directly (Direct Post-QR Leakage Optimisation). Mechanism study only.",
       "S3", "S3_DPLO", "SC203-INT4-DPLO"),
    _m("Comp-LDCT-ProjGPTQ4", "mechanism", "Comp", "LDCT", "ProjGPTQ", 4,
       "One GPTQ pass with the projected Hessian P_perp Sigma P_perp (P_perp projects off the stored subspace): "
       "same bytes and encode time as Comp-LDCT-GPTQ4. Pilot-8 classes only.",
       "Projected_S2", "SC203-INT4-Proj"),
    _m("Comp-LDCT-CD4", "mechanism", "Comp", "LDCT", "CD", 4,
       "Equal-compute coordinate-descent control for Comp-LDCT-DPLO4.",
       "CD_Surrogate", "SC203-INT4-CDSur"),
    # ---------------------------------------------------------------- controls
    _m("Comp-INT8", "control", "Comp", "none", "INT8", 8,
       "PCA complement basis, per-column INT8 + FP16 scale, QR at load. Higher-budget INT8 reference baseline (<= 256 KiB).",
       "SC203 B+", "B+", "B0", "SC203-INT8", "SC203-BPlus-256KiB", "adaptive-INT8", "SC203 B+ (INT8)"),
    _m("Comp-FP16", "control", "Comp", "none", "FP16", 16,
       "PCA complement basis stored in FP16 (no quantization)."),
    _m("Comp-FP32", "control", "Comp", "none", "FP32", 32,
       "Oracle: the same complement columns as the compressed bank, unquantized FP32.",
       "FP32 minor, same cols"),
    _m("Adapt-INT8", "control", "Adapt", "none", "INT8", 8,
       "Comp-INT8 recipe with the adaptive side rule, on non-DINOv2 backbones (may store the PCA side)."),
    _m("Adapt-LDCT-RTN4", "control", "Adapt", "LDCT", "RTN", 4,
       "Comp-LDCT-RTN4 recipe with the adaptive side rule, on non-DINOv2 backbones."),
    _m("Adapt-LDCT-GPTQ4", "control", "Adapt", "LDCT", "GPTQ", 4,
       "Comp-LDCT-GPTQ4 recipe with the adaptive side rule, on non-DINOv2 backbones."),
    # ---------------------------------------------------------------- baselines (same features)
    _m("PCA-FP16", "baseline", "PCA", "none", "FP16", 16,
       "Principal PCA subspace in FP16: uncompressed SubspaceAD-style reference (adapted to 2 scales 392+784).",
       "Top FP16 (reference)", "SubspaceAD-FP16", "top FP16"),
    _m("PCA-FP32", "baseline", "PCA", "none", "FP32", 32,
       "Principal PCA subspace in FP32 (same-rank oracle for the PCA side)."),
    _m("PCA-INT8", "baseline", "PCA", "none", "INT8", 8,
       "Principal PCA subspace, per-column INT8: the obvious way to shrink the reference.",
       "Top INT8", "Top-PCA-INT8", "top-INT8"),
    _m("PCA-RTN4", "baseline", "PCA", "none", "RTN", 4,
       "Principal PCA subspace, INT4 round-to-nearest without rotation."),
    _m("PCA-DCT2D-RTN4", "baseline", "PCA", "DCT2D", "RTN", 4,
       "Principal PCA subspace with the 2D-DCT INT4 codec."),
    _m("PCA-LDCT-RTN4", "baseline", "PCA", "LDCT", "RTN", 4,
       "Principal PCA subspace with left DCT + RTN INT4 (fair-top control)."),
    _m("PCA-LDCT-Clip4", "baseline", "PCA", "LDCT", "Clip", 4,
       "Principal PCA subspace with left DCT + MSE-clip INT4 (fair-top control).",
       "top INT4 clip"),
    _m("PCA-LDCT-GPTQ4", "baseline", "PCA", "LDCT", "GPTQ", 4,
       "Principal PCA subspace with the full proposed INT4 recipe (fair-top control).",
       "Top + S2 (fair top)"),
    _m("RP-PCA-FP16", "baseline", "RP-PCA", "random projection", "FP16", 16,
       "Random projection to d dims, then PCA, stored in FP16 (original sizing rule).",
       "RP-PCA orig"),
    _m("RP-PCA-Tight-FP16", "baseline", "RP-PCA", "random projection", "FP16", 16,
       "RP-PCA with a binary search over the projection size so the bank uses the whole byte budget.",
       "RP-PCA Tight", "RP-PCA tight (8C)"),
    _m("Mahalanobis-LW", "baseline", "Gaussian", "none", "FP32", 32,
       "Global patch Mahalanobis distance with Ledoit-Wolf covariance (not spatial PaDiM).",
       "Mahalanobis (LW, full)"),
    _m("DiagGauss-LW", "baseline", "Gaussian", "none", "FP32", 32,
       "Diagonal Gaussian floor (ignores feature correlations).", "Diagonal Gaussian", "A2"),
    _m("MeanOnly", "baseline", "Gaussian", "none", "FP32", 32,
       "Distance to the mean feature only (lowest floor).", "Mean-only ||x-mu||^2", "A1"),
    _m("Coreset-FP16-1NN", "baseline", "Memory bank", "none", "FP16", 16,
       "Greedy coreset of patch features in FP16, plain 1-NN scoring (no PatchCore re-weighting)."),
    _m("Coreset-INT8-1NN", "baseline", "Memory bank", "none", "INT8", 8,
       "Greedy coreset sized to the byte budget, INT8 patches, plain 1-NN scoring."),
    _m("Coreset-PQ16-1NN", "baseline", "Memory bank", "none", "PQ", None,
       "Coreset compressed with product quantization (M=32, K=16, FP16 codebooks), 1-NN scoring."),
    _m("Coreset-PQ32-1NN", "baseline", "Memory bank", "none", "PQ", None,
       "Coreset compressed with product quantization (M=32, K=32, FP16 codebooks), 1-NN scoring."),
    _m("Coreset-PQ64-1NN", "baseline", "Memory bank", "none", "PQ", None,
       "Coreset compressed with product quantization (M=32, K=64, FP16 codebooks), 1-NN scoring."),
)

METHOD_BY_NAME: dict[str, Method] = {m.name: m for m in METHODS}

# Legacy names that refer to work kept OUT of this repository, with the name we
# would give them, so questions in the presentation can still be answered.
OUT_OF_SCOPE: tuple[tuple[str, str, str], ...] = (
    ("V4 ... V14, V14_final_w55_autohflip_256k", "TriHybrid (3 backbones)", "Teammate track (DINOv2 + DINOv3 + WRN50, ~309 MiB encoder); Dev-27 only, no holdout."),
    ("baseline_package_v1 (RTX 5050)", "Companion replication", "Independent re-run on an RTX 5050; adds KMeans-INT8-1NN, Coreset1%-kNN, Random10%-kNN."),
    ("PatchCore (10 variants), AnomalyDINO", "PatchCore / AnomalyDINO", "Upstream code, different backbone and resolution; reference only."),
    ("Dinomaly, INP-Former, RD4AD, SuperSimpleNet, RAD-DINOv3", "(do not cite)", "Old budget-cut trainable runs in legacy_handoff/; not comparable."),
    ("v2_*", "Head ablations on the old v2 model", "Stage 2 head ablations of the legacy v2 model (the M5 ones are in this repo)."),
    ("Pilot v2, HAC, Hybrid*, Multiscale v1/v2, PA1-PA4, v1_btad", "Legacy Gen 0-2", "Earlier team prototypes (pre center-crop fix 5e811ba)."),
)

# Exact legacy arm stems -> method. Budget suffixes and scale/backbone/block
# prefixes are stripped before this lookup (see parse_legacy).
ARM_TO_METHOD: dict[str, str] = {
    # proposed
    "Bplus_int8": "Comp-INT8", "Bplus": "Comp-INT8", "B0": "Comp-INT8", "int8": "Comp-INT8",
    "int8_adaptive": "Comp-INT8",
    "S2": "Comp-LDCT-GPTQ4", "S2_gptq_int4": "Comp-LDCT-GPTQ4", "S2_gptq4": "Comp-LDCT-GPTQ4",
    "H_lambda_1.0_S2": "Comp-LDCT-GPTQ4", "minor_S2": "Comp-LDCT-GPTQ4", "s2_minor": "Comp-LDCT-GPTQ4",
    "s2": "Comp-LDCT-GPTQ4", "b4_ldct_gptq": "Comp-LDCT-GPTQ4", "lasq_gptq4": "Comp-LDCT-GPTQ4",
    "b4_gptq": "Comp-LDCT-GPTQ4", "gptq": "Comp-LDCT-GPTQ4", "lasq": "Comp-LDCT-GPTQ4",
    # ablations
    "C1": "Comp-LDCT-RTN4", "C1_left_dct_rtn": "Comp-LDCT-RTN4", "C1_dctL4": "Comp-LDCT-RTN4",
    "H_lambda_0.0_C1": "Comp-LDCT-RTN4", "int4_dct_left": "Comp-LDCT-RTN4", "minor_C1": "Comp-LDCT-RTN4",
    "ldct_rtn4": "Comp-LDCT-RTN4", "b4_ldct_rtn": "Comp-LDCT-RTN4",
    "b4_rtn_peak": "Comp-LDCT-RTN4", "rtn": "Comp-LDCT-RTN4", "rtn4_peak": "Comp-LDCT-RTN4",
    "b3_ldct_gptq": "Comp-LDCT-GPTQ3", "b3_ldct_rtn": "Comp-LDCT-RTN3",
    "b3_gptq": "Comp-LDCT-GPTQ3", "b3_rtn_peak": "Comp-LDCT-RTN3",
    "b2_ldct_gptq": "Comp-LDCT-GPTQ2", "b2_ldct_rtn": "Comp-LDCT-RTN2",
    "b2_gptq": "Comp-LDCT-GPTQ2", "b2_rtn_peak": "Comp-LDCT-RTN2",
    "b4_gptq_projh": "Comp-LDCT-ProjGPTQ4",
    "rot_had256_gptq4": "Comp-Had256-GPTQ4", "rot_had256_rtn4": "Comp-Had256-RTN4",
    "C0": "Comp-DCT2D-RTN4", "C0_2ddct_int4": "Comp-DCT2D-RTN4", "C0_dct4": "Comp-DCT2D-RTN4",
    "dct2d_rtn_C0": "Comp-DCT2D-RTN4", "int4_dct_2d": "Comp-DCT2D-RTN4", "dct2d_rtn4": "Comp-DCT2D-RTN4",
    "S1": "Comp-LDCT-Clip4", "S1_mse_clip": "Comp-LDCT-Clip4", "S1_clip4": "Comp-LDCT-Clip4",
    "ldct_clip4": "Comp-LDCT-Clip4",
    "int4_raw": "Comp-RTN4", "raw_rtn": "Comp-RTN4", "minor_raw_rtn": "Comp-RTN4", "raw_rtn4": "Comp-RTN4",
    "raw_gptq": "Comp-GPTQ4", "raw_gptq4": "Comp-GPTQ4",
    "dct2d_gptq": "Comp-DCT2D-GPTQ4", "dct2d_gptq4": "Comp-DCT2D-GPTQ4",
    "int4_dct_right": "Comp-RDCT-RTN4", "int4_haar_left": "Comp-Haar-RTN4", "haar_left4": "Comp-Haar-RTN4",
    "S2_weighted_minor_lw": "Comp-LDCT-GPTQ4-EigW", "lw_minor": "Comp-LDCT-GPTQ4-EigW",
    # controls
    "twoscale_fp16_adaptive": "Comp-FP16", "minor_fp16": "Comp-FP16", "fp16_minor": "Comp-FP16",
    "fp32_matched": "Comp-FP32", "minor_fp32_same_rank": "Comp-FP32", "fp32_same_rank": "Comp-FP32",
    "fp32_sM_minor256": "Comp-FP32", "fp32_oracle": "Comp-FP32", "oracle_fp32": "Comp-FP32", "oracle": "Comp-FP32",
    "adaptive_C1": "Adapt-LDCT-RTN4", "adaptive_S2": "Adapt-LDCT-GPTQ4", "s2_adaptive": "Adapt-LDCT-GPTQ4",
    "fp32_full": "Comp-FP32", "fp32_sM_minor": "Comp-FP32", "fp32_sT_top": "PCA-FP32",
    # Stage 9 labels
    "C1_rtn": "Comp-LDCT-RTN4", "S1_mseclip": "Comp-LDCT-Clip4", "S2_gptq": "Comp-LDCT-GPTQ4",
    "S3": "Comp-LDCT-DPLO4", "S3_DPLO": "Comp-LDCT-DPLO4", "S3_DPLO_GPTQ_sw2": "Comp-LDCT-DPLO4",
    "minor_S3_DPLO": "Comp-LDCT-DPLO4",
    "Projected_S2": "Comp-LDCT-ProjGPTQ4", "CD_Surrogate": "Comp-LDCT-CD4", "minor_CD_Surrogate": "Comp-LDCT-CD4",
    # baselines
    "top_fp16": "PCA-FP16", "twoscale_fp16_top": "PCA-FP16", "fp16_top": "PCA-FP16", "fp16": "PCA-FP16", "pca_fp16": "PCA-FP16",
    "top_fp32_same_rank": "PCA-FP32", "top_fp32_matched": "PCA-FP32",
    "fp32_s0_full": "PCA-FP32", "fp32_sT_top256": "PCA-FP32",
    "top_int8": "PCA-INT8", "int8_top": "PCA-INT8",
    "top_int4_raw": "PCA-RTN4", "top_int4_dct": "PCA-DCT2D-RTN4",
    "top_left_dct_rtn": "PCA-LDCT-RTN4",
    "top_left_dct_s1": "PCA-LDCT-Clip4", "top_s1": "PCA-LDCT-Clip4",
    "top_left_dct_s2": "PCA-LDCT-GPTQ4", "top_S2": "PCA-LDCT-GPTQ4", "s2_top": "PCA-LDCT-GPTQ4", "pca_gptq4": "PCA-LDCT-GPTQ4",
    "rp_pca_fp16": "RP-PCA-FP16", "rp_pca_tight_fp16": "RP-PCA-Tight-FP16", "rp_pca_tight": "RP-PCA-Tight-FP16",
    "full_mahalanobis_lw": "Mahalanobis-LW", "maha_lw": "Mahalanobis-LW", "mahalanobis_lw": "Mahalanobis-LW",
    "diag_lw": "DiagGauss-LW", "diag_gauss": "DiagGauss-LW", "diag_gauss_lw": "DiagGauss-LW", "mean_only": "MeanOnly",
    "coreset_fp16": "Coreset-FP16-1NN", "coreset_int8": "Coreset-INT8-1NN",
    "coreset_pq_K16": "Coreset-PQ16-1NN", "coreset_pq_K32": "Coreset-PQ32-1NN",
    "coreset_pq_K64": "Coreset-PQ64-1NN",
}

# Arm stems that are hyper-parameter variants of a method.
ARM_VARIANTS: dict[str, tuple[str, str]] = {
    "B1": ("Comp-INT8", "no load-time QR"),
    "no_qr": ("Comp-LDCT-GPTQ4", "no load-time QR"),
    "S1_diagH_clip": ("Comp-LDCT-Clip4", "diag(H)-weighted clip"),
    "ldct_clip4_diagw": ("Comp-LDCT-Clip4", "diag(H)-weighted clip"),
    "H_lambda_0.5": ("Comp-LDCT-GPTQ4", "Hessian off-diagonal x0.5"),
    "gptq_h_interp05": ("Comp-LDCT-GPTQ4", "Hessian off-diagonal x0.5"),
    "gptq_h_identity": ("Comp-LDCT-GPTQ4", "Hessian=I"),
    "gptq_h_diag": ("Comp-LDCT-GPTQ4", "Hessian=diag"),
    "S1_plus_S2": ("Comp-LDCT-GPTQ4", "MSE-clip scales + GPTQ"),
    "S3_DPLO_locked": ("Comp-LDCT-DPLO4", "locked Pilot-8 configuration"),
    "oracle_fp32_b3cols": ("Comp-FP32", "3-bit column count"),
    "oracle_fp32_b2cols": ("Comp-FP32", "2-bit column count"),
    "rot_rand0_gptq4": ("Comp-Haar-GPTQ4", "seed 0"),
    "rot_rand1_gptq4": ("Comp-Haar-GPTQ4", "seed 1"),
    "rot_rand2_gptq4": ("Comp-Haar-GPTQ4", "seed 2"),
    "rot_rand0_rtn4": ("Comp-Haar-RTN4", "seed 0"),
    "rot_rand1_rtn4": ("Comp-Haar-RTN4", "seed 1"),
    "rot_rand2_rtn4": ("Comp-Haar-RTN4", "seed 2"),
    # Tier 5 Dev-27 GPTQ optimality, stronger RTN, CD-10, and oracle mechanism arms
    "b4_rtn_mseclip": ("Comp-LDCT-Clip4", "56-grid MSE-clip"),
    "b4_rtn_diaghclip": ("Comp-LDCT-Clip4", "diag(H)-weighted 56-grid clip"),
    "b4_rtn_diagh": ("Comp-LDCT-Clip4", "diag(H)-weighted 56-grid clip"),
    "b4_rtn_asym": ("Comp-LDCT-RTN4", "asymmetric min-max"),
    "b4_rtn_group64": ("Comp-LDCT-RTN4", "group-64 scales"),
    "b3_rtn_mseclip": ("Comp-LDCT-RTN3", "56-grid MSE-clip"),
    "b3_rtn_diaghclip": ("Comp-LDCT-RTN3", "diag(H)-weighted 56-grid clip"),
    "b3_rtn_asym": ("Comp-LDCT-RTN3", "asymmetric min-max"),
    "b3_rtn_group64": ("Comp-LDCT-RTN3", "group-64 scales"),
    "b4_gptq_cd10": ("Comp-LDCT-CD4", "GPTQ init, 10 sweeps"),
    "b4_rtn_cd10": ("Comp-LDCT-CD4", "RTN init, 10 sweeps"),
    "b3_gptq_cd10": ("Comp-LDCT-GPTQ3", "+ 10-pass CD"),
    "b3_rtn_cd10": ("Comp-LDCT-RTN3", "+ 10-pass CD"),
    "b2_gptq_cd10": ("Comp-LDCT-GPTQ2", "+ 10-pass CD"),
    "b2_rtn_cd10": ("Comp-LDCT-RTN2", "+ 10-pass CD"),
    "oracle_fp32_contig": ("Comp-FP32", "contiguous complement"),
    "oracle_fp32_strided": ("Comp-FP32", "strided complement"),
}

# Stage 9 DPLO solver / stability variants (prefix DPLO_)
DPLO_VARIANTS: dict[str, str] = {
    "RTN": "initialised from RTN codes", "pm1_sw2": "+/-1 code moves, 2 sweeps", "sw1": "1 sweep",
    "sw3": "3 sweeps", "sw5": "5 sweeps", "grad_top05": "update the top 5 % columns by gradient",
    "grad_top10": "update the top 10 % columns by gradient", "grad_top25": "update the top 25 % columns by gradient",
    "random_10": "update 10 % random columns", "col_reverse": "column order reversed",
    "col_eigdesc": "column order by eigenvalue", "col_graddesc": "column order by gradient",
    "sigma_off": "conditioning gate off", "sigma_025": "conditioning gate 0.25", "sigma_075": "conditioning gate 0.75",
    "scale_unitnorm": "unit-norm column rescaling", "moment_fp16": "FP16 second moment",
}

# Stage 2 head ablations of the first INT4 model (prefix M5_): suffix -> (blocks, variant)
M5_VARIANTS: dict[str, tuple[str, str]] = {
    "core_raw_nocal_noctx_blur": ("5-8", ""),
    "core_raw_nocal_noctx_noblur": ("5-8", "no blur"),
    "alpha0.0_ctx0": ("5-8", "+ spatial calibration (alpha 0)"),
    "alpha0.0_ctx1": ("5-8", "+ spatial calibration (alpha 0) + K-means context head"),
    "alpha0.16_ctx0": ("5-8", "+ spatial calibration (alpha 0.16)"),
    "alpha0.16_ctx1": ("5-8", "+ spatial calibration (alpha 0.16) + K-means context head"),
    "core_global_deep": ("5-8", "+ global image head (deep)"),
    "core_global_deep_early": ("5-8", "+ global image head (deep + early)"),
    "blocks5to9_core": ("5-9", ""),
    "blocks5to9_alpha0.0_ctx0": ("5-9", "+ spatial calibration (alpha 0)"),
}

# Labels found in the data that belong to out-of-scope work.
EXCLUDED_ARMS: dict[str, str] = {
    "v1_btad": "Legacy Gen-2 multiscale v1 model (out of scope)",
}

# Stage 0-5 CSVs encode the method as "<side>[_strided]_<codec>[_rankprop]_<budget>[_qr0|_qr1]".
_TAG_RE = re.compile(
    r"^(?:real_)?(adaptive|minor|top)(_strided)?_(fp16|int8|int4_dct|int4_raw)(_rankprop)?_(\d+k|full)(?:_qr([01]))?$"
)
_TAG_CODEC = {
    ("Comp", "fp16"): "Comp-FP16", ("Comp", "int8"): "Comp-INT8",
    ("Comp", "int4_dct"): "Comp-DCT2D-RTN4", ("Comp", "int4_raw"): "Comp-RTN4",
    ("PCA", "fp16"): "PCA-FP16", ("PCA", "int8"): "PCA-INT8",
    ("PCA", "int4_dct"): "PCA-DCT2D-RTN4", ("PCA", "int4_raw"): "PCA-RTN4",
}
_BUDGET_RE = re.compile(r"^(.*?)_(\d+k|full)$")
_BLOCK_PREFIX = {
    "early_1_4__": "1-4", "mid_5_8__": "5-8", "late_8_11__": "8-11",
    "blk_early_1_4_": "1-4", "blk_midplus_5_9_": "5-9", "blk_late_8_11_": "8-11",
}
_RES_PREFIX_RE = re.compile(r"^res_(\d+(?:_\d+)?)_(.*)$")
_LOWN_PREFIX_RE = re.compile(r"^lown_N(\d+)_s(\d+)_(.*)$")
_TIER5_16K_SENS_RE = re.compile(r"^b4_gptq_16k_(g(?:0|1|1e1|1e3|1e4)|off(?:025|050|075))$")
_LOCAL_GLOB_RE = re.compile(r"^glob_(2s|1s784|1s392)_gptq4_(\d+k)$")
_LOCAL_UNCOMP_RE = re.compile(r"^uncomp_(1s784|2s_hyb)_k(\d+)$")
_LOCAL_SUBSPACE_RE = re.compile(
    r"^(hyb|s784|s392|sym|asym)_k(\d+(?:_\d+)?)_(?:b([234])_(gptq|rtn)|(oracle))_(\d+k)(?:_([a-z0-9]+))?$"
)
_LOCAL_SUFFIX_LABELS = {
    "altroute": "routing=nearest",
    "near": "routing=nearest",
    "minall": "routing=min_all",
    "fdivm": "fusion=div_m",
    "fraw": "fusion=raw",
    "fmax": "fusion=max",
    "fgeom": "fusion=geom",
    "fw2575": "weights=0.25/0.75",
    "mufp16": "means=fp16",
    "muldct": "means=int8_ldct",
    "noshrink": "no shrinkage",
    "calreg": "cal=reg",
    "sp2080": "split=20/80",
}
_TIER5_SENS_LABELS = {
    "g0": "damping gamma=0",
    "g1e4": "damping gamma=1e-4",
    "g1e3": "damping gamma=1e-3",
    "g1e1": "damping gamma=0.1",
    "g1": "damping gamma=1.0",
    "off025": "Hessian off-diagonal x0.25",
    "off050": "Hessian off-diagonal x0.50",
    "off075": "Hessian off-diagonal x0.75",
}
_S2_100PCT_VARIANT_RE = re.compile(r"^s2_(\d+k)_(.+)$")
_S2_100PCT_VARIANTS = {
    "fusion_20_80": "fusion 0.2/0.8", "fusion_30_70": "fusion 0.3/0.7",
    "fusion_50_50": "fusion 0.5/0.5", "fusion_60_40": "fusion 0.6/0.4",
    "fusion_70_30": "fusion 0.7/0.3",
    "blur_none": "no blur", "blur_box3": "box blur 3x3", "blur_gauss25": "Gaussian blur k=25",
    "mtop_0.5pct": "top-k=0.5%", "mtop_2.0pct": "top-k=2.0%",
    "strided": "strided complement columns",
    "rank_prop": "rank-proportional budget split",
    "bytesplit_40_60": "40/60 fusion-ratio budget split",
}
_BACKBONE_LABEL = {"dinov2_s14": "DINOv2-S/14-reg4", "wrn50": "WideResNet-50", "wrn50_2": "WideResNet-50",
                   "clip_b16": "CLIP ViT-B/16", "clip_vit_b16": "CLIP ViT-B/16"}


class UnknownLegacyName(KeyError):
    """Raised when a legacy label cannot be mapped (keeps the naming gate honest)."""


@dataclass(frozen=True)
class Parsed:
    method: str
    budget: str = ""
    scales: str = DEFAULT_SCALES
    backbone: str = DEFAULT_BACKBONE
    blocks: str = DEFAULT_BLOCKS
    variant: str = ""
    qr: bool = True

    @property
    def label(self) -> str:
        """Method name as printed in tables (adds -noQR for the QR-off control)."""
        return self.method if self.qr else f"{self.method}-noQR"


def parse_legacy(arm: str, *, backbone: str | None = None, side: str | None = None) -> Parsed:
    """Translate one legacy experiment label into a method name + attributes.

    ``backbone`` / ``side`` are the values of a ``backbone`` / ``side`` column when the
    source CSV has one (Stage 6 M1 stores the same codec once per side).
    Raises :class:`UnknownLegacyName` for labels that are neither mapped nor
    explicitly excluded, and ``ValueError`` for excluded labels.
    """
    parsed = _parse(arm, backbone)
    if side == "top" and parsed.method.startswith("Comp-"):
        pca = "PCA-" + parsed.method[len("Comp-"):]
        if pca not in METHOD_BY_NAME:
            raise UnknownLegacyName(f"{arm} on the PCA side")
        parsed = Parsed(pca, parsed.budget, parsed.scales, parsed.backbone, parsed.blocks, parsed.variant, parsed.qr)
    return parsed


def _parse(arm: str, backbone: str | None) -> Parsed:
    if arm in EXCLUDED_ARMS:
        raise ValueError(f"{arm!r} is excluded: {EXCLUDED_ARMS[arm]}")
    attrs: dict[str, object] = {}
    stem = arm

    if stem.startswith("M5_") and stem[3:] in M5_VARIANTS:  # Stage 2 head ablations (first INT4 model)
        blocks, variant = M5_VARIANTS[stem[3:]]
        return Parsed("Comp-DCT2D-RTN4", budget="full", blocks=blocks, variant=variant)
    if stem.startswith("b59_"):  # Stage 2 matched control with DINOv2 blocks 5..9
        stem, attrs["blocks"] = stem[4:], "5-9"
    if stem.startswith("DPLO_") and stem[5:] in DPLO_VARIANTS:  # Stage 9 solver / stability ablations
        return Parsed("Comp-LDCT-DPLO4", variant=DPLO_VARIANTS[stem[5:]])

    for prefix, blocks in _BLOCK_PREFIX.items():
        if stem.startswith(prefix):
            stem, attrs["blocks"] = stem[len(prefix):], blocks
    res_m = _RES_PREFIX_RE.match(stem)
    if res_m:
        attrs["scales"] = res_m.group(1).replace("_", "+")
        stem = res_m.group(2)
    if stem.startswith("s14_"):
        stem, attrs["backbone"] = stem[4:], "DINOv2-S/14-reg4"
    if stem.startswith("b14_"):
        stem, attrs["backbone"] = stem[4:], DEFAULT_BACKBONE
    if stem.startswith("vitg_"):
        stem, attrs["backbone"], attrs["scales"], attrs["blocks"] = stem[5:], "DINOv2-G/14-reg4", "672", "22-28"
    for side in ("392", "784"):
        if stem.startswith(f"single_{side}_"):
            stem, attrs["scales"] = stem[len(f"single_{side}_"):], side
    is_dino_b14 = backbone is None or backbone.startswith("dinov2_b14") or backbone == DEFAULT_BACKBONE
    if backbone and not is_dino_b14:
        attrs["backbone"] = _BACKBONE_LABEL.get(backbone, backbone)

    s2_var = _S2_100PCT_VARIANT_RE.match(stem)
    if s2_var:
        b_tok, tail = s2_var.groups()
        if tail in ("single_392", "single_784"):
            return Parsed("Comp-LDCT-GPTQ4", budget=b_tok, scales=tail.split("_")[1], **attrs)
        if tail in _S2_100PCT_VARIANTS:
            return Parsed("Comp-LDCT-GPTQ4", budget=b_tok, variant=_S2_100PCT_VARIANTS[tail], **attrs)

    lown_m = _LOWN_PREFIX_RE.match(stem)
    if lown_m:
        n_val, seed_val, tail = lown_m.groups()
        sub = _parse(tail, backbone)
        tag_v = f"low-N (N={n_val}, seed {seed_val})"
        var = f"{sub.variant}; {tag_v}" if sub.variant else tag_v
        return Parsed(sub.method, sub.budget, sub.scales, sub.backbone, sub.blocks, var, sub.qr)

    t5_sens = _TIER5_16K_SENS_RE.match(stem)
    if t5_sens:
        return Parsed("Comp-LDCT-GPTQ4", budget="16k", variant=_TIER5_SENS_LABELS[t5_sens.group(1)], **attrs)

    lg = _LOCAL_GLOB_RE.match(stem)
    if lg:
        sc_tok, b_tok = lg.groups()
        sc = "392+784" if sc_tok == "2s" else sc_tok[2:]
        return Parsed("Comp-LDCT-GPTQ4", budget=b_tok, scales=sc, **attrs)

    lu = _LOCAL_UNCOMP_RE.match(stem)
    if lu:
        arch_tok, k_tok = lu.groups()
        sc = "784" if arch_tok == "1s784" else "392+784"
        k_lbl = f"1/{k_tok}" if arch_tok == "2s_hyb" else k_tok
        return Parsed("Comp-FP32", budget="full", scales=sc, variant=f"local {arch_tok} K={k_lbl}", **attrs)

    ls = _LOCAL_SUBSPACE_RE.match(stem)
    if ls:
        arch_tok, k_tok, bits_tok, solver_tok, ora_tok, b_tok, suf_tok = ls.groups()
        sc = "784" if arch_tok == "s784" else ("392" if arch_tok == "s392" else "392+784")
        if ora_tok:
            method = "Comp-FP32"
        elif solver_tok == "gptq":
            method = f"Comp-LDCT-GPTQ{bits_tok}"
        else:
            method = f"Comp-LDCT-RTN{bits_tok}"
        k_lbl = f"1/{k_tok}" if arch_tok == "hyb" else (f"{k_tok}/{k_tok}" if arch_tok == "sym" else k_tok.replace("_", "/"))
        var_parts = [f"local {arch_tok} K={k_lbl}"]
        if suf_tok:
            var_parts.append(_LOCAL_SUFFIX_LABELS.get(suf_tok, suf_tok))
        return Parsed(method, budget=b_tok, scales=sc, variant="; ".join(var_parts), **attrs)

    tag = _TAG_RE.match(stem)
    if tag:
        side, strided, codec, rankprop, budget, qr = tag.groups()
        store = "PCA" if side == "top" else "Comp"
        variants = []
        if strided:
            variants.append("strided complement columns")
        if rankprop:
            variants.append("rank-proportional budget split")
        return Parsed(
            method=_TAG_CODEC[(store, codec)], budget=budget, variant="; ".join(variants),
            qr=(qr != "0"), **attrs,
        )

    budget = ""
    if stem not in ARM_TO_METHOD and stem not in ARM_VARIANTS:
        m = _BUDGET_RE.match(stem)
        if m and (m.group(1) in ARM_TO_METHOD or m.group(1) in ARM_VARIANTS):
            stem, budget = m.group(1), m.group(2)
    if stem == "fp32_sT_top256" or stem == "fp32_sM_minor256":
        budget = "256k (same columns)"
    elif stem == "fp32_s0_full":
        budget = "full"

    variant = ""
    qr = True
    if stem in ARM_TO_METHOD:
        method = ARM_TO_METHOD[stem]
    elif stem in ARM_VARIANTS:
        method, variant = ARM_VARIANTS[stem]
        if stem == "B1":
            qr, variant = False, ""
        elif stem == "no_qr":
            qr, variant, budget = False, "", "64k"
    elif stem.startswith("S2_gamma_"):
        method, variant = "Comp-LDCT-GPTQ4", f"damping gamma={stem[len('S2_gamma_'):]}"
    elif stem.startswith("gamma_"):
        method, budget, variant = "Comp-LDCT-GPTQ4", "64k", f"damping gamma={stem[len('gamma_'):]}"
    elif stem.startswith("S2_order_"):
        method, variant = "Comp-LDCT-GPTQ4", f"act-order={stem[len('S2_order_'):]}"
    elif stem.startswith("order_"):
        method, budget, variant = "Comp-LDCT-GPTQ4", "64k", f"act-order={stem[len('order_'):]}"
    elif stem.startswith("tau_"):
        tau_val = stem[len("tau_"):]
        method = "Comp-LDCT-GPTQ4" if float(tau_val) >= 0.99 else "Adapt-LDCT-GPTQ4"
        budget, variant = "64k", f"tau={tau_val}"
    elif stem.startswith("S2_64k_"):
        method, budget, variant = "Comp-LDCT-GPTQ4", "64k", f"post-processing={stem[len('S2_64k_'):]}"
    else:
        raise UnknownLegacyName(arm)

    # Adaptive-side banks on DINOv2-B/14 always select the complement (verified 27/27 classes);
    # on other backbones they may store the PCA side, so name them honestly.
    if is_dino_b14 and stem == "s2_adaptive":
        method = "Comp-LDCT-GPTQ4"
    if not is_dino_b14 and stem in ("Bplus", "Bplus_int8", "int8_adaptive"):
        method = "Adapt-INT8"
    if stem == "diag_gauss_lw" and budget == "6k":
        budget = "floor_6k"
    elif stem == "mean_only" and budget == "3k":
        budget = "floor_3k"
    return Parsed(method=method, budget=budget, variant=variant, qr=qr, **attrs)


def methods_by_role(role: str) -> list[Method]:
    return [m for m in METHODS if m.role == role]


def all_aliases() -> Iterable[tuple[str, str]]:
    """Yield (legacy label, method) for every human-facing and arm-level alias."""
    for m in METHODS:
        for a in m.aliases:
            yield a, m.name
    for arm, name in ARM_TO_METHOD.items():
        yield arm, name
    for arm, (name, variant) in ARM_VARIANTS.items():
        yield arm, f"{name} ({variant or 'no load-time QR'})"
