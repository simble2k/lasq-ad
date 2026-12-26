"""Per-class memory bank: encode under a byte budget, serialize, load with QR.

Sources (copied verbatim, numerics and byte layout unchanged):
  sc203_bplus/subspace_codec.py      SubspaceCodecConfig, _encode_scale_payload, serialize_class_bank,
                                     deserialize_class_bank, _estimate_fixed_overhead_bytes,
                                     allocate_columns_for_budget, encode_class_bank,
                                     principal_angle_sin_max, load_class_bank
  sc203_bplus/stage8_mechanisms.py   encode_stage8_subspace_bank (here: encode_int4_bank)

The high-level entry point is :func:`encode_bank`, which takes a method name from
:mod:`lasq_ad.naming` (e.g. ``"Comp-LDCT-GPTQ4"``) and a budget in KiB.

Byte layout ("SC3B" container, one per product class)::

    b"SC3B" | uint32 header length | JSON header | raw arrays (mu, basis, scales per scale)

``raw_bytes`` (the number reported as "KiB" everywhere in the results) is the
length of this whole payload, header included.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import struct
from time import perf_counter
from typing import Any
import zlib

import numpy as np
import torch

from .pca import VALID_MINOR_STRATEGIES, VALID_SIDES, PCASpectrum, select_basis
from .quantizers import (
    S2_GAMMA,
    bytes_per_column,
    dequantize_int8_columns,
    quantize_int4_columns,
    quantize_int8_columns,
    quantize_pack_int4_columns,
    unpack_dequant_int4_columns,
)
from .rotation import dct2_matrix

MAGIC = b"SC3B"
VALID_CODECS = ("fp16", "int8", "int4_raw", "int4_dct")
VALID_ALLOC_MODES = ("equal", "rank_proportional")


@dataclass(frozen=True)
class SubspaceCodecConfig:
    """Codec specification of one bank (field names kept from the original code)."""

    side_mode: str = "adaptive"            # top | minor | adaptive
    codec: str = "int4_dct"                # fp16 | int8 | int4_raw | int4_dct
    minor_strategy: str = "contiguous"     # contiguous | strided
    use_qr: bool = True                    # load-time reduced QR for all codecs
    budget_bytes: int | None = None        # None = full rank; int = hard raw byte cap
    allocation_mode: str = "equal"         # equal (50/50) | rank_proportional (r392:r784)
    scale_weights: tuple[float, ...] = (0.4, 0.6)
    blur_sigma: float = 4.0                # matches SubspaceAD k=3, sigma=4.0 (0.0 disables)
    blur_ksize: int = 3

    def __post_init__(self) -> None:
        if self.side_mode not in VALID_SIDES:
            raise ValueError(f"Invalid side_mode: {self.side_mode}")
        if self.codec not in VALID_CODECS:
            raise ValueError(f"Invalid codec: {self.codec}")
        if self.minor_strategy not in VALID_MINOR_STRATEGIES:
            raise ValueError(f"Invalid minor_strategy: {self.minor_strategy}")
        if self.allocation_mode not in VALID_ALLOC_MODES:
            raise ValueError(f"Invalid allocation_mode: {self.allocation_mode}")


# --------------------------------------------------------------------------- container
def _encode_scale_payload(
    spectrum: PCASpectrum,
    side_mode: str,
    codec: str,
    *,
    max_cols: int | None = None,
    minor_strategy: str = "contiguous",
) -> tuple[dict, dict[str, np.ndarray], torch.Tensor]:
    """Encode a single scale into exact raw arrays and return true basis U_m for angle audit."""
    chosen_side, u_true, full_m = select_basis(
        spectrum, side_mode, max_cols=max_cols, minor_strategy=minor_strategy
    )
    dim, m = int(u_true.shape[0]), int(u_true.shape[1])
    mu_fp16 = np.ascontiguousarray(spectrum.mu.numpy().astype(np.float16))
    arrays: dict[str, np.ndarray] = {"mu": mu_fp16}

    if codec == "fp16":
        arrays["basis"] = np.ascontiguousarray(u_true.numpy().astype(np.float16))
    elif codec == "int8":
        q, sc = quantize_int8_columns(u_true)
        arrays["basis"] = q
        arrays["scales"] = sc
    elif codec == "int4_raw":
        packed, sc = quantize_pack_int4_columns(u_true)
        arrays["basis"] = packed
        arrays["scales"] = sc
    elif codec == "int4_dct":
        if m > 0:
            c_d = dct2_matrix(dim, dtype=torch.float32)
            c_m = dct2_matrix(m, dtype=torch.float32)
            v = (c_d @ u_true) @ c_m.T
        else:
            v = u_true
        packed, sc = quantize_pack_int4_columns(v)
        arrays["basis"] = packed
        arrays["scales"] = sc
    else:
        raise ValueError(f"Invalid codec: {codec}")

    scale_meta = {
        "dim": dim,
        "m": m,
        "full_m": full_m,
        "k_top": spectrum.k_top,
        "side": chosen_side,
        "codec": codec,
        "arrays": {
            name: {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            for name, arr in arrays.items()
        },
    }
    return scale_meta, arrays, u_true


def serialize_class_bank(header: dict, ordered_arrays: list[np.ndarray]) -> bytes:
    """Deterministic raw uncompressed binary container: MAGIC(4) + HLEN(4) + JSON + raw arrays."""
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    chunks = [MAGIC, struct.pack("<I", len(header_bytes)), header_bytes]
    for arr in ordered_arrays:
        chunks.append(np.ascontiguousarray(arr).tobytes())
    return b"".join(chunks)


def deserialize_class_bank(payload: bytes) -> tuple[dict, list[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Deserialize raw binary container back into (header, per_scale_arrays, extra_arrays)."""
    if len(payload) < 8 or payload[:4] != MAGIC:
        raise ValueError("Invalid SC3B class bank magic")
    hlen = struct.unpack("<I", payload[4:8])[0]
    offset = 8 + hlen
    if offset > len(payload):
        raise ValueError("Truncated SC3B header")
    header = json.loads(payload[8:offset].decode("utf-8"))

    scales_arrays: list[dict[str, np.ndarray]] = []
    for sm in header["scales"]:
        arr_dict: dict[str, np.ndarray] = {}
        for name in sorted(sm["arrays"].keys()):
            spec = sm["arrays"][name]
            nbytes = int(spec["nbytes"])
            raw = payload[offset : offset + nbytes]
            if len(raw) != nbytes:
                raise ValueError(f"Truncated array {name}")
            arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
            arr_dict[name] = arr
            offset += nbytes
        scales_arrays.append(arr_dict)

    extra_arrays: dict[str, np.ndarray] = {}
    for name in sorted(header.get("extra_arrays", {}).keys()):
        spec = header["extra_arrays"][name]
        nbytes = int(spec["nbytes"])
        raw = payload[offset : offset + nbytes]
        if len(raw) != nbytes:
            raise ValueError(f"Truncated extra array {name}")
        extra_arrays[name] = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
        offset += nbytes

    if offset != len(payload):
        raise ValueError(f"Unexpected trailing bytes: {len(payload) - offset}")
    return header, scales_arrays, extra_arrays


# --------------------------------------------------------------------------- budget allocation
def _estimate_fixed_overhead_bytes(
    spectra: list[PCASpectrum],
    config: SubspaceCodecConfig,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> int:
    """Measure exact overhead with m=0 columns (plus small margin for JSON digit width)."""
    scale_metas = []
    ordered = []
    for sp in spectra:
        sm, arrs, _ = _encode_scale_payload(
            sp, config.side_mode, config.codec, max_cols=0, minor_strategy=config.minor_strategy
        )
        scale_metas.append(sm)
        for name in sorted(arrs.keys()):
            ordered.append(arrs[name])

    extra_meta = {}
    if extra_arrays:
        for name in sorted(extra_arrays.keys()):
            arr = np.ascontiguousarray(extra_arrays[name])
            extra_meta[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
            ordered.append(arr)

    header = {
        "v": 1,
        "side_mode": config.side_mode,
        "codec": config.codec,
        "use_qr": config.use_qr,
        "minor_strategy": config.minor_strategy,
        "alloc": config.allocation_mode,
        "sw": list(config.scale_weights),
        "scales": scale_metas,
        "extra_arrays": extra_meta,
    }
    base_len = len(serialize_class_bank(header, ordered))
    # Reserve up to 32 bytes for larger integer strings in JSON (e.g., m=0 -> m=384, nbytes=0 -> 147456)
    return base_len + 32


def allocate_columns_for_budget(
    spectra: list[PCASpectrum],
    config: SubspaceCodecConfig,
    *,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[list[int], bool]:
    """Allocate per-scale column caps strictly under config.budget_bytes (raw uncompressed).

    Returns (max_cols_per_scale, feasible).
    """
    n_scales = len(spectra)
    full_ranks = [
        sp.k_top if (config.side_mode == "top" or (config.side_mode == "adaptive" and sp.adaptive_side == "top")) else sp.k_minor
        for sp in spectra
    ]
    if config.budget_bytes is None:
        return full_ranks, True

    overhead = _estimate_fixed_overhead_bytes(spectra, config, extra_arrays=extra_arrays)
    remaining = config.budget_bytes - overhead
    if remaining < 0:
        return [0] * n_scales, False

    if config.allocation_mode == "equal":
        weights = [1.0 / n_scales] * n_scales
    elif config.allocation_mode == "rank_proportional":
        r_sum = sum(max(1, r) for r in full_ranks)
        weights = [max(1, r) / r_sum for r in full_ranks]
    else:
        raise ValueError(f"Unknown allocation_mode: {config.allocation_mode}")

    caps = []
    for sp, w, fr in zip(spectra, weights, full_ranks, strict=True):
        bpc = bytes_per_column(sp.dim, config.codec)
        alloc_b = int(math.floor(remaining * w))
        caps.append(min(fr, max(0, alloc_b // bpc)))
    return caps, True


# --------------------------------------------------------------------------- encoders
def encode_class_bank(
    spectra: list[PCASpectrum],
    config: SubspaceCodecConfig,
    *,
    extra_arrays: dict[str, np.ndarray] | None = None,
    extra_meta_fields: dict | None = None,
) -> dict:
    """Encode multi-scale PCA spectra (FP16 / INT8 / RTN4 / DCT2D-RTN4) under a byte budget."""
    caps, alloc_ok = allocate_columns_for_budget(spectra, config, extra_arrays=extra_arrays)

    def _pack_with_caps(cur_caps: list[int]) -> tuple[bytes, dict, list[torch.Tensor]]:
        scale_metas = []
        ordered = []
        true_bases = []
        for sp, cap in zip(spectra, cur_caps, strict=True):
            sm, arrs, u_true = _encode_scale_payload(
                sp, config.side_mode, config.codec, max_cols=cap, minor_strategy=config.minor_strategy
            )
            scale_metas.append(sm)
            true_bases.append(u_true)
            for name in sorted(arrs.keys()):
                ordered.append(arrs[name])

        extra_meta = {}
        if extra_arrays:
            for name in sorted(extra_arrays.keys()):
                arr = np.ascontiguousarray(extra_arrays[name])
                extra_meta[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "nbytes": int(arr.nbytes)}
                ordered.append(arr)

        header = {
            "v": 1,
            "side_mode": config.side_mode,
            "codec": config.codec,
            "use_qr": config.use_qr,
            "minor_strategy": config.minor_strategy,
            "alloc": config.allocation_mode,
            "sw": list(config.scale_weights),
            "scales": scale_metas,
            "extra_arrays": extra_meta,
        }
        if extra_meta_fields:
            header["meta"] = extra_meta_fields
        raw_bytes = serialize_class_bank(header, ordered)
        return raw_bytes, header, true_bases

    raw_bytes, header, true_bases = _pack_with_caps(caps)
    feasible = alloc_ok

    # Strictly enforce budget_bytes down to the exact serialized byte
    if config.budget_bytes is not None and len(raw_bytes) > config.budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > config.budget_bytes and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            raw_bytes, header, true_bases = _pack_with_caps(cur_caps)
        feasible = len(raw_bytes) <= config.budget_bytes

    zip_bytes = len(zlib.compress(raw_bytes, level=6))
    basis_only_bytes = sum(
        int(sm["arrays"]["basis"]["nbytes"]) for sm in header["scales"]
    )
    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "raw_bytes": len(raw_bytes),
        "zip_bytes": zip_bytes,
        "basis_only_bytes": basis_only_bytes,
        "feasible": bool(feasible),
        "payload_sha256": sha256(raw_bytes).hexdigest(),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "full_ranks": [int(sm["full_m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
    }


def encode_int4_bank(
    spectra: list[PCASpectrum],
    covs_f64: list[torch.Tensor],
    *,
    budget_bytes: int | None,
    side_mode: str = "adaptive",
    transform: str = "left_dct",
    solver: str = "gptq",
    hessian_mode: str = "full",
    offdiag_lambda: float = 1.0,
    gamma: float = S2_GAMMA,
    order_mode: str = "desc",
    use_s1_clip: bool = False,
    s1_diag_weighted: bool = False,
    minor_strategy: str = "contiguous",
    allocation_mode: str = "equal",
    scale_weights: tuple[float, ...] = (0.4, 0.6),
    use_qr: bool = True,
    extra_meta_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode an INT4 variant (LDCT / DCT2D / no rotation x RTN / Clip / GPTQ) into an SC3B container.

    Uses decoder codec ``"int4_dct"`` for ``left_dct`` and ``dct_2d`` (only the left
    C_D^T is inverted at load time) and ``"int4_raw"`` for ``raw``, so
    :func:`load_class_bank` decodes it unchanged: +0 bytes, same decoder.
    Verbatim copy of ``encode_stage8_subspace_bank`` (Stage 8), with
    ``minor_strategy`` and ``allocation_mode`` exposed for ablations.
    """
    codec_name = "int4_raw" if transform == "raw" else "int4_dct"
    cfg = SubspaceCodecConfig(
        side_mode=side_mode,
        codec=codec_name,
        minor_strategy=minor_strategy,
        use_qr=use_qr,
        budget_bytes=budget_bytes,
        allocation_mode=allocation_mode,
        scale_weights=scale_weights,
    )
    caps, alloc_ok = allocate_columns_for_budget(spectra, cfg)

    def _pack_once(cur_caps: list[int]) -> tuple[bytes, dict[str, Any], list[torch.Tensor], list[dict[str, Any]]]:
        scale_metas: list[dict[str, Any]] = []
        ordered_arrs: list[np.ndarray] = []
        true_bases: list[torch.Tensor] = []
        q_diags: list[dict[str, Any]] = []

        for s_idx, (sp, cap) in enumerate(zip(spectra, cur_caps, strict=True)):
            chosen_side, u_true, full_m = select_basis(
                sp, side_mode, max_cols=cap, minor_strategy=minor_strategy
            )
            dim, m = int(u_true.shape[0]), int(u_true.shape[1])
            mu_fp16 = np.ascontiguousarray(sp.mu.numpy().astype(np.float16))
            packed, sc_np, q_diag = quantize_int4_columns(
                u_true,
                covs_f64[s_idx],
                transform=transform,
                solver=solver,
                hessian_mode=hessian_mode,
                offdiag_lambda=offdiag_lambda,
                gamma=gamma,
                order_mode=order_mode,
                use_s1_clip=use_s1_clip,
                s1_diag_weighted=s1_diag_weighted,
            )
            arrs = {"mu": mu_fp16, "basis": packed, "scales": sc_np}
            sm = {
                "dim": dim,
                "m": m,
                "full_m": full_m,
                "k_top": sp.k_top,
                "side": chosen_side,
                "codec": codec_name,
                "arrays": {
                    k: {"dtype": str(a.dtype), "shape": list(a.shape), "nbytes": int(a.nbytes)}
                    for k, a in arrs.items()
                },
            }
            scale_metas.append(sm)
            true_bases.append(u_true)
            q_diags.append(q_diag)
            for k in sorted(arrs.keys()):
                ordered_arrs.append(arrs[k])

        header: dict[str, Any] = {
            "v": 1,
            "side_mode": cfg.side_mode,
            "codec": codec_name,
            "use_qr": cfg.use_qr,
            "minor_strategy": cfg.minor_strategy,
            "alloc": cfg.allocation_mode,
            "sw": list(cfg.scale_weights),
            "scales": scale_metas,
            "extra_arrays": {},
        }
        if extra_meta_fields:
            header["meta"] = extra_meta_fields
        raw_bytes = serialize_class_bank(header, ordered_arrs)
        return raw_bytes, header, true_bases, q_diags

    raw_bytes, header, true_bases, q_diags = _pack_once(caps)
    feasible = alloc_ok
    if budget_bytes is not None and len(raw_bytes) > budget_bytes:
        cur_caps = list(caps)
        while len(raw_bytes) > budget_bytes and any(c > 0 for c in cur_caps):
            idx = int(np.argmax(cur_caps))
            cur_caps[idx] -= 1
            raw_bytes, header, true_bases, q_diags = _pack_once(cur_caps)
        feasible = len(raw_bytes) <= budget_bytes

    return {
        "payload": raw_bytes,
        "header": header,
        "true_bases": true_bases,
        "q_diags": q_diags,
        "raw_bytes": len(raw_bytes),
        "slack_bytes": (int(budget_bytes) - len(raw_bytes)) if budget_bytes is not None else 0,
        "feasible": bool(feasible),
        "cols_per_scale": [int(sm["m"]) for sm in header["scales"]],
        "sides_per_scale": [str(sm["side"]) for sm in header["scales"]],
        "payload_sha256": sha256(raw_bytes).hexdigest(),
    }


# --------------------------------------------------------------------------- method recipes
# name -> (encoder, keyword arguments). "class" = encode_class_bank, "int4" = encode_int4_bank.
# Comp-* methods run the original adaptive side rule and then require that every
# scale selected the complement (always true on DINOv2); Adapt-* skip that check.
RECIPES: dict[str, tuple[str, dict[str, Any]]] = {
    "Comp-FP16": ("class", {"side_mode": "adaptive", "codec": "fp16"}),
    "Comp-INT8": ("class", {"side_mode": "adaptive", "codec": "int8"}),
    "Comp-RTN4": ("class", {"side_mode": "adaptive", "codec": "int4_raw"}),
    "Comp-DCT2D-RTN4": ("class", {"side_mode": "adaptive", "codec": "int4_dct"}),
    "Comp-LDCT-RTN4": ("int4", {"side_mode": "adaptive", "transform": "left_dct", "solver": "rtn"}),
    "Comp-LDCT-Clip4": ("int4", {"side_mode": "adaptive", "transform": "left_dct", "solver": "rtn", "use_s1_clip": True}),
    "Comp-LDCT-GPTQ4": ("int4", {"side_mode": "adaptive", "transform": "left_dct", "solver": "gptq"}),
    "Comp-GPTQ4": ("int4", {"side_mode": "adaptive", "transform": "raw", "solver": "gptq"}),
    "Comp-DCT2D-GPTQ4": ("int4", {"side_mode": "adaptive", "transform": "dct_2d", "solver": "gptq"}),
    "Adapt-INT8": ("class", {"side_mode": "adaptive", "codec": "int8"}),
    "Adapt-LDCT-RTN4": ("int4", {"side_mode": "adaptive", "transform": "left_dct", "solver": "rtn"}),
    "Adapt-LDCT-GPTQ4": ("int4", {"side_mode": "adaptive", "transform": "left_dct", "solver": "gptq"}),
    "PCA-FP16": ("class", {"side_mode": "top", "codec": "fp16"}),
    "PCA-INT8": ("class", {"side_mode": "top", "codec": "int8"}),
    "PCA-RTN4": ("class", {"side_mode": "top", "codec": "int4_raw"}),
    "PCA-DCT2D-RTN4": ("class", {"side_mode": "top", "codec": "int4_dct"}),
    "PCA-LDCT-RTN4": ("int4", {"side_mode": "top", "transform": "left_dct", "solver": "rtn"}),
    "PCA-LDCT-Clip4": ("int4", {"side_mode": "top", "transform": "left_dct", "solver": "rtn", "use_s1_clip": True}),
    "PCA-LDCT-GPTQ4": ("int4", {"side_mode": "top", "transform": "left_dct", "solver": "gptq"}),
}
NEEDS_COVARIANCE = {name for name, (kind, _) in RECIPES.items() if kind == "int4"}


def encode_bank(
    spectra: list[PCASpectrum],
    method: str,
    *,
    budget_kib: float | None = None,
    covs: list[torch.Tensor] | None = None,
    use_qr: bool = True,
    side_mode: str | None = None,
    minor_strategy: str = "contiguous",
    allocation_mode: str = "equal",
    scale_weights: tuple[float, ...] | None = None,
    gamma: float | None = None,
    order_mode: str | None = None,
    hessian_mode: str | None = None,
    offdiag_lambda: float | None = None,
    s1_diag_weighted: bool | None = None,
) -> dict[str, Any]:
    """Encode one class bank with a named method (see :mod:`lasq_ad.naming`).

    ``spectra``: one :class:`~lasq_ad.pca.PCASpectrum` per input scale (e.g. 392 and 784
    for two-scale DINOv2, or a single 224 px scale for CLIP / WideResNet-50).
    ``budget_kib``: hard cap on the serialized payload (KiB = 1024 bytes); ``None`` = full rank.
    ``covs``: float64 build covariance per scale, required by the INT4 methods
    that go through :func:`encode_int4_bank` (it is the GPTQ Hessian).
    ``side_mode``: optional override; pass ``"minor"`` with ``Comp-*`` to force the
    complement side on non-DINOv2 backbones (e.g. WRN50, CLIP) or low ``tau``.
    ``scale_weights``: fusion weights per scale; defaults to ``(0.4, 0.6)`` for
    two-scale banks and equal weights (e.g. ``(1.0,)`` for single-scale banks) otherwise.
    Additional ablation knobs (``minor_strategy``, ``allocation_mode``,
    ``gamma``, ``order_mode``, ``hessian_mode``, ``offdiag_lambda``, ``s1_diag_weighted``)
    default to the locked protocol values.
    """
    if not spectra:
        raise ValueError("spectra must be non-empty")
    if method not in RECIPES:
        raise KeyError(f"No encoder in this package for {method!r}; available: {sorted(RECIPES)}")
    kind, base_kwargs = RECIPES[method]
    kwargs = dict(base_kwargs)
    if side_mode is not None:
        if method.startswith("Comp-") and side_mode == "top":
            raise ValueError(f"{method} cannot use side_mode='top'; use a 'PCA-*' method instead.")
        if method.startswith("PCA-") and side_mode == "minor":
            raise ValueError(f"{method} cannot use side_mode='minor'; use a 'Comp-*' method instead.")
        kwargs["side_mode"] = side_mode
    if scale_weights is None:
        resolved_weights: tuple[float, ...] = (
            (0.4, 0.6) if len(spectra) == 2 else tuple(1.0 / len(spectra) for _ in spectra)
        )
    else:
        resolved_weights = tuple(float(w) for w in scale_weights)
        if len(resolved_weights) != len(spectra):
            raise ValueError(f"Expected {len(spectra)} scale_weights, got {len(resolved_weights)}")
    kwargs["minor_strategy"] = minor_strategy
    kwargs["allocation_mode"] = allocation_mode
    kwargs["scale_weights"] = resolved_weights

    int4_overrides = {
        "gamma": gamma,
        "order_mode": order_mode,
        "hessian_mode": hessian_mode,
        "offdiag_lambda": offdiag_lambda,
        "s1_diag_weighted": s1_diag_weighted,
    }
    provided_int4 = {k: v for k, v in int4_overrides.items() if v is not None}

    budget_bytes = None if budget_kib is None else int(round(float(budget_kib) * 1024))
    if kind == "class":
        if provided_int4:
            raise ValueError(f"{method} does not support INT4 GPTQ/Clip options: {sorted(provided_int4)}")
        enc = encode_class_bank(
            spectra, SubspaceCodecConfig(budget_bytes=budget_bytes, use_qr=use_qr, **kwargs)
        )
    else:
        if covs is None:
            raise ValueError(f"{method} needs the float64 build covariance of every scale (covs=...)")
        kwargs.update(provided_int4)
        enc = encode_int4_bank(spectra, covs, budget_bytes=budget_bytes, use_qr=use_qr, **kwargs)
    if method.startswith("Comp-") and any(s != "minor" for s in enc["sides_per_scale"]):
        raise ValueError(
            f"{method}: the adaptive side rule stored the PCA side on some scale "
            f"({enc['sides_per_scale']}); report this bank as 'Adapt-{method[5:]}' "
            f"or pass side_mode='minor' to force the complement side."
        )
    enc["method"] = method if use_qr else f"{method}-noQR"
    return enc


# --------------------------------------------------------------------------- decoding
def principal_angle_sin_max(u_true: torch.Tensor, q_hat: torch.Tensor) -> float:
    """Compute exact largest principal angle sin(theta_max) = ||Q - U (U^T Q)||_2 (cancellation-free)."""
    if u_true.shape[1] == 0 or q_hat.shape[1] == 0:
        return 0.0 if (u_true.shape[1] == 0 and q_hat.shape[1] == 0) else 1.0
    u, _ = torch.linalg.qr(u_true.to(device=q_hat.device, dtype=torch.float64), mode="reduced")
    q, _ = torch.linalg.qr(q_hat.to(dtype=torch.float64), mode="reduced")
    # Exact sine of largest principal angle without sqrt(1 - cos^2) precision loss near 0
    diff = q - u @ (u.T @ q)
    sv = torch.linalg.svdvals(diff)
    return float(sv.max().clamp(0.0, 1.0).item())


def load_class_bank(
    payload: bytes,
    device: torch.device,
    *,
    true_bases: list[torch.Tensor] | None = None,
    compute_diagnostics: bool = True,
) -> dict:
    """Deserialize bank, dequantize, undo left DCT if applicable, and run load-time reduced QR.

    Timing (`load_ms` and `load_breakdown_ms`) strictly measures deserialize + dequant/DCT + QR
    and EXCLUDES diagnostic Gram/principal-angle verification overhead.
    """
    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    _sync()
    t_des_0 = perf_counter()
    header, scales_arrays, extra_arrays = deserialize_class_bank(payload)
    use_qr = bool(header.get("use_qr", True))
    deserialize_ms = (perf_counter() - t_des_0) * 1000.0

    heads = []
    diagnostics = []
    q_vram_bytes = 0
    dequant_dct_ms = 0.0
    qr_ms = 0.0

    for idx, (sm, arrs) in enumerate(zip(header["scales"], scales_arrays, strict=True)):
        dim = int(sm["dim"])
        m = int(sm["m"])
        codec = str(sm["codec"])
        side = str(sm["side"])

        _sync()
        t_dq_0 = perf_counter()
        mu = torch.as_tensor(arrs["mu"], device=device, dtype=torch.float32)

        if m == 0:
            q_mat = torch.zeros((dim, 0), device=device, dtype=torch.float32)
            _sync()
            dequant_dct_ms += (perf_counter() - t_dq_0) * 1000.0
            eff_rank = 0
            ortho_err = 0.0
        else:
            if codec == "fp16":
                u_hat = torch.as_tensor(arrs["basis"], device=device, dtype=torch.float32)
            elif codec == "int8":
                u_hat = dequantize_int8_columns(arrs["basis"], arrs["scales"], device)
            elif codec == "int4_raw":
                u_hat = unpack_dequant_int4_columns(arrs["basis"], arrs["scales"], dim, device)
            elif codec == "int4_dct":
                v_hat = unpack_dequant_int4_columns(arrs["basis"], arrs["scales"], dim, device)
                c_d = dct2_matrix(dim, device=device, dtype=torch.float32)
                # Undo ONLY left C_D^T; right C_m^T leaves span(U) strictly invariant!
                u_hat = c_d.T @ v_hat
            else:
                raise ValueError(f"Unknown codec: {codec}")
            _sync()
            dequant_dct_ms += (perf_counter() - t_dq_0) * 1000.0

            t_qr_0 = perf_counter()
            if use_qr:
                q_mat, r_mat = torch.linalg.qr(u_hat, mode="reduced")
            else:
                q_mat, r_mat = u_hat, None
            _sync()
            qr_ms += (perf_counter() - t_qr_0) * 1000.0

            if compute_diagnostics:
                if use_qr and r_mat is not None:
                    diag_r = torch.diagonal(r_mat).abs()
                    tol = max(dim, m) * torch.finfo(torch.float32).eps * float(diag_r.max().item() if diag_r.numel() else 1.0)
                    eff_rank = int((diag_r > tol).sum().item())
                else:
                    eff_rank = int(torch.linalg.matrix_rank(q_mat).item())
                gram = q_mat.T @ q_mat
                eye = torch.eye(m, device=device, dtype=torch.float32)
                ortho_err = float(torch.linalg.norm(gram - eye, ord="fro").item())
            else:
                eff_rank = m
                ortho_err = 0.0

        q_vram_bytes += int(q_mat.nelement() * q_mat.element_size() + mu.nelement() * mu.element_size())
        sin_max = (
            principal_angle_sin_max(true_bases[idx], q_mat)
            if (compute_diagnostics and true_bases is not None)
            else None
        )
        heads.append({"mu": mu, "Q": q_mat, "side": side, "dim": dim, "m": m, "codec": codec})
        diagnostics.append({
            "scale_idx": idx,
            "side": side,
            "m": m,
            "full_m": int(sm["full_m"]),
            "eff_rank": eff_rank,
            "rank_deficient": eff_rank < m,
            "orthonorm_fro_err": ortho_err,
            "sin_theta_max": sin_max,
        })

    load_ms = deserialize_ms + dequant_dct_ms + qr_ms
    return {
        "header": header,
        "heads": heads,
        "extra_arrays": extra_arrays,
        "load_ms": load_ms,
        "load_breakdown_ms": {
            "deserialize_ms": deserialize_ms,
            "dequant_dct_ms": dequant_dct_ms,
            "qr_ms": qr_ms,
            "total_ms": load_ms,
        },
        "q_vram_bytes": q_vram_bytes,
        "diagnostics": diagnostics,
    }


def load_bank(payload: bytes, device: str | torch.device = "cpu", **kwargs: Any) -> dict:
    """Convenience wrapper around :func:`load_class_bank` accepting a device string."""
    return load_class_bank(payload, torch.device(device), **kwargs)
