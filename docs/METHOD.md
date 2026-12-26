# Method

## 1. The detector being compressed

```mermaid
flowchart LR
    A[Image] --> B[Frozen DINOv2-B/14-reg4<br/>inputs 392 px and 784 px<br/>mean of blocks 5-8]
    B --> C[Patch tokens x in R^768]
    C --> D[Score per patch<br/>distance to the normal subspace]
    D --> E[Upsample 224x224, blur k=3 sigma=4<br/>fuse 0.4 x M392 + 0.6 x M784]
    E --> F[Anomaly map<br/>image score = mean of top 1 % pixels]
    G[(Per-class bank<br/>mu, basis Q)] --> D
```

For every product class, the defect-free training images give patch tokens. Their mean `mu` and covariance `Sigma` are computed exactly in float64 (`lasq_ad/pca.py: fit_pca_spectrum`). The eigenvectors are split at the smallest `k` that explains `tau = 0.99` of the variance:

- `U_top` (k columns, the **PCA** side, ~600 of 768 on DINOv2), and
- `U_comp` (768 − k columns, the **Comp**lement side, ~168 of 768).

A patch is anomalous if it leaves the normal subspace. With `z = x − mu`:

```
score_PCA(x)  = || z − U_top U_top^T z ||^2      (residual after projecting on the PCA side)
score_Comp(x) = || U_comp^T z ||^2               (energy in the complement)
```

Because `[U_top, U_comp]` is an orthonormal basis, the two scores are **identical** at full rank (`tests/test_math.py::test_complement_and_pca_scores_agree_at_full_rank`). Only the bank — `mu` plus the stored basis — differs per class; the backbone is shared.

## 2. What each name token means

| Token | Operation | Code |
| :--- | :--- | :--- |
| `PCA` / `Comp` | store `U_top` or `U_comp` | `pca.select_basis(side_mode="top" / "minor")` |
| `Adapt` | per scale, store whichever side has fewer columns (`adaptive` rule, ties go to PCA). On DINOv2 it always chose `Comp` (every adaptive bank of Stage 1: 270 class × budget rows, both scales), so DINOv2 results are named `Comp-*`; `encode_bank` refuses a `Comp-*` name if the rule ever picks the PCA side. | `pca.PCASpectrum.adaptive_side` |
| `INT8` | per column `s = max|u| / 127` stored as FP16, codes `round(u / s)` in [−127, 127] | `quantizers.quantize_int8_columns` |
| `RTN4` | per column `s = max|v| / 7`, codes `round(v / s)` in [−7, 7], two codes per byte | `quantizers.quantize_pack_int4_columns`, `quantize_int4_columns(solver="rtn")` |
| `Clip4` | like RTN4 but the scale is `alpha * max|v| / 7` with `alpha` in {1.00, 0.95, …, 0.60} chosen per column by squared error | `quantizers._choose_s1_clipped_scales` |
| `GPTQ4` | rows quantized one by one (largest Hessian diagonal first); each rounding error is fed forward to the not-yet-quantized rows through the Cholesky factor of `H^{-1}`, with `H = C_D Sigma C_D^T + gamma * tr(Sigma)/D * I`, `gamma = 0.01` | `quantizers.quantize_int4_columns(solver="gptq")` |
| `LDCT` | `V = C_D U`: orthonormal DCT-II along the 768-D feature axis | `rotation.left_dct` |
| `DCT2D` | `V = C_D U C_m^T`: also mixes the m columns | `rotation.dct_2d` |
| `QR` | at load: dequantize, undo `C_D` (`U_hat = C_D^T V_hat`), then reduced QR so the basis is orthonormal again | `bank.load_class_bank` |

### Why the right-hand DCT is free

`U C_m^T` spans the same subspace as `U`, and the load-time QR only depends on the span. So the decoder only undoes the left factor, and `Comp-DCT2D-RTN4`, `Comp-LDCT-RTN4` and `Comp-LDCT-GPTQ4` share one decoder and one byte layout (`tests/test_math.py::test_right_rotation_does_not_change_the_span`). The Stage 6 ablation showed it is the **left** rotation that matters: a right-only DCT (`Comp-RDCT-RTN4`) barely helps, while any left orthogonal rotation — DCT or random Haar — gives the full gain ([table](../results/tables/rotation_64k.md)).

### Why GPTQ helps

The score error caused by a basis error `dU` on a normal patch is governed by `dU^T Sigma dU`, not by `||dU||^2`. GPTQ minimises the former (`tests/test_math.py::test_gptq_reduces_covariance_weighted_error`). With no correlations to exploit (`H = I`) it reduces exactly to round-to-nearest (`test_gptq_with_identity_hessian_equals_rtn`). The extra work happens once, offline; the stored bytes and the decoder are unchanged.

## 3. Fitting a byte budget

`bank.allocate_columns_for_budget` measures the fixed overhead (header + `mu`) and splits the remaining bytes equally between the two input scales, then keeps as many columns per scale as fit. For the complement, the kept columns are the **lowest-variance** directions (the tail of the spectrum), which are the most sensitive to small defects. `encode_bank` then removes columns one at a time until the serialized payload is under the cap, so the reported KiB is the exact size of the file that would be shipped.

Bytes per stored column (D = 768): FP16 1,536 · INT8 770 · INT4 386 (384 code bytes + one FP16 scale).

## 4. Container format

One file per class: `b"SC3B"` + header length + JSON header (dimensions, side, codec, column counts) + raw arrays (`mu` in FP16, codes, FP16 scales). `bank.serialize_class_bank` / `deserialize_class_bank`. The parity tests check that this package writes the same bytes as the original code for every method and budget.

## 5. How results are measured (`lasq_ad/metrics.py`)

The metric code is copied verbatim from the original repository, and `tests/test_metrics.py` checks it against the original output.

- **AUPRO@5 %** (`ExtendedLocalization`, `evaluate_predictions`):
  1. Each connected defect region (8-connectivity) gets its overlap with the thresholded anomaly map.
  2. These overlaps are averaged over regions.
  3. The result is integrated over false-positive rates from 0 to 5 % and normalised to 0–100.
  
  It rewards outlining every defect, small ones included, while the clean background stays quiet.
- **Small-AUPRO@5**: the same metric over the smallest quarter of regions only. **Pixel AP / AUROC**: over all pixels. **I-AUROC**: image AUROC on the image score.
- **Paired image-cluster bootstrap** (`paired_image_bootstrap`):
  - The two methods are compared on the same resampled images: whole images are resampled per class, with all their regions.
  - Classes are averaged per replicate, with 10,000 replicates in the experiments.
  - The 95 % interval of the difference gives the verdict with a ±0.50 pp equivalence margin.
- `exact_aupro_reference` is a slow all-threshold implementation that validates the fast one, including on tied scores and skewed resamples.

## 6. Ablation controls and protocol variants in `lasq_ad/`

The package defaults match the locked Stage 0–9 protocol: two-scale DINOv2-B/14-reg4 with fixed input resolutions (`392` and `784` px) and fixed transformer blocks (`5–8`), `preprocessing="center-crop"`, `tau = 0.99`, `gamma = 0.01`, descending Hessian-diagonal row order (`order_mode="desc"`), load-time QR enabled (`use_qr=True`), fusion weights `(0.4, 0.6)`, Gaussian blur (`k = 3`, `sigma = 4`), and `224×224` anomaly maps.

The library also exposes the controls needed for the sensitivity, mechanism, and cross-backbone ablations (including the separate 100%-train full-frame track evaluated at `256×256`):

- **Feature extractors (`lasq_ad/features.py`):** DINOv2-B/14-reg4 and DINOv2-S/14-reg4 (`load_dinov2_encoder(arch="b14"|"s14")`, fixed scales `392` + `784` and blocks `5–8`), single-scale CLIP ViT-B/16 (`224` px, blocks `5–8`, post-norm average), and single-scale WideResNet-50-2 (`224` px, `layer2` + upsampled `layer3` with 3×3 average pooling). Pass `preprocessing="full-frame"` for full-frame resizing.
- **Threshold and side controls:** `pca.make_spectrum_for_tau` sweeps `tau` without refitting PCA; `bank.encode_bank` accepts `side_mode="minor"` to force the complement side on non-DINOv2 backbones, `use_qr=False` for `-noQR` controls, `gamma`, `order_mode`, `hessian_mode`, `offdiag_lambda`, `minor_strategy`, `allocation_mode`, and `scale_weights` (defaulting to `(0.4, 0.6)` for two-scale banks and `(1.0,)` for single-scale banks).
- **Scoring controls (`lasq_ad/scoring.py`):** `score_images` / `score_multiscale_bank` accept `out_size` (e.g. `(256, 256)` for the 100%-train track), `blur_mode` (`"none"`, `"box3"`, `"gaussian_k3_s4"`, `"gaussian_k25_s4"`), `scale_weights`, and `mtop_frac`.

## 7. Baselines on the same features

All baselines use the identical DINOv2 tokens and scales, so differences come from the memory model only:

- **PCA-FP16 / PCA-INT8 / PCA-LDCT-\***: the PCA side, truncated to the budget (the obvious way to shrink SubspaceAD).
- **RP-PCA-FP16 / RP-PCA-Tight-FP16**: random projection then PCA; "Tight" binary-searches the projection size so the bank uses the whole budget.
- **Coreset-\*-1NN**: a greedy coreset of patch features (FP16, INT8 or product-quantized with M = 32 sub-vectors), scored by plain nearest neighbour.
- **Mahalanobis-LW, DiagGauss-LW, MeanOnly**: Gaussian ceilings and floors at fixed sizes.

These are re-implementations under stated assumptions (2-scale adaptation, global not spatial Mahalanobis, 1-NN without PatchCore re-weighting) — see [RESULTS.md](RESULTS.md).
