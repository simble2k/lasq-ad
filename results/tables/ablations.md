# Ablations and robustness: question -> answer -> table

Compact index of every design, mechanism, sensitivity, and robustness study across both protocols (Stage 0-9 80% build split and 100% official train full-frame).

## Stage 0-9 (80% build split, Dev-27 unless stated)

| Question | Short answer | Tables |
| :--- | ---: | ---: |
| Which part of the INT4 codec matters? | Rotation before rounding and GPTQ both add accuracy at the same bytes. | [ablation_64k.md](ablation_64k.md), [rotation_64k.md](rotation_64k.md), [encoder_selection_stage7.md](encoder_selection_stage7.md), [encoder_selection_gates.md](encoder_selection_gates.md) |
| Why store the complement and not the PCA side? | Cut to a budget, keeping the low-variance tail of the complement beats keeping the leading PCA directions, even without quantization. | [truncation_side.md](truncation_side.md), [int4_side_full_rank.md](int4_side_full_rank.md), [hypotheses_stage1.md](hypotheses_stage1.md) |
| Do extra heads (calibration, context, global) help? | Head-free 83.66 at 156.12 KiB; the best head reaches 84.30 but needs 288.83 KiB. | [head_free_pipeline.md](head_free_pipeline.md) |
| Why DINOv2 blocks 5-8? | Blocks 5-9 are higher on Dev-27 (84.52 vs 83.66); 5-8 were frozen before the blind sets. Early blocks are far worse. | [blocks_5_8_vs_5_9.md](blocks_5_8_vs_5_9.md), [cross_backbone.md](cross_backbone.md) |
| Are the hyper-parameters tuned? | GPTQ damping 0 ... 1: 83.18-83.34 AUPRO@5; tau 0.98 / 0.99 / 0.995: 83.12 / 83.27 / 83.27 (at 0.95 and below the adaptive rule switches to the PCA side); a 3x3 blur and 0.4/0.6 fusion are near the best tested settings. | [hyperparameter_sensitivity.md](hyperparameter_sensitivity.md) |
| How to split bytes between scales / which columns? | Alternatives gain up to ~0.75 pp AUPRO@5 at 64 KiB but lose Pixel AP; INCONC at 64 KiB, EQUIV at 128 KiB, so the simple default stays. | [column_allocation.md](column_allocation.md) |
| Is the load-time QR needed? | It restores an orthonormal basis for ~1 ms and 0 bytes. | [qr_ablation.md](qr_ablation.md) |
| Why does MVTec AD 2 (public) reverse AUPRO? | PCA-side truncation shifts the detector towards tiny regions; FP32 banks show the same effect. | [ad2_mechanism.md](ad2_mechanism.md), [fidelity_to_full_detector.md](fidelity_to_full_detector.md), [ad2_classf1_audit.md](ad2_classf1_audit.md) |
| Does the error bound hold? | 648/648 Dev-27 cases. | [postqr_leakage_m3.md](postqr_leakage_m3.md) |
| Few normal images? | Accuracy changes little from 16 to 128 build images. | [robustness_nbuild.md](robustness_nbuild.md) |
| Does the center crop hide defects? | Full-frame MVTec AD keeps the same ranking. | [mvtec_fullframe.md](mvtec_fullframe.md) |
| Can a better 4-bit optimiser beat GPTQ? | Headroom to the unquantized oracle: -0.254 pp @ 16 KiB / +0.184 pp @ 32 KiB / +0.145 pp @ 64 KiB / +0.097 pp @ 128 KiB. | [stage9_ceiling.md](stage9_ceiling.md), [stage9_pilot.md](stage9_pilot.md) |
| Are the wins per class or driven by a few classes? | Class-level BCa intervals, sign-flip p-values, W/T/L. | [class_level_stats.md](class_level_stats.md) |

## 100% official train (full-frame, 256x256, Dev-27)

| Question | Short answer | Tables |
| :--- | ---: | ---: |
| Main 64 KiB & rate-quality on 100% train? | Comp-LDCT-GPTQ4 reaches 84.39 at 63.97 KiB (WIN vs Comp-INT8 82.54, PCA-LDCT-GPTQ4 81.87, Comp-LDCT-RTN4 83.72); full rank matches PCA-FP16 (85.13 vs 85.13, 10.6x smaller); EQUIV to FP32 oracle at 64 KiB (84.41). | [benchmark_100pct_results.md](benchmark_100pct_results.md) |
| Rotation x quantizer, Hessian & M3 bound? | At 64 KiB: no rotation 78.12 -> left DCT 83.72 -> Clip 84.00 -> full-H GPTQ 84.39 (H=I/diag drop to 83.72); M3 bound holds in 1,458/1,458 cases. | [benchmark_100pct_ablations.md](benchmark_100pct_ablations.md) |
| Input resolutions & DINOv2 block depth? | 392+784 (84.39) beats 392+518 (82.71, WIN) and is INCONC vs 518+784 (84.75); blocks 5-8 beat early 1-4 (69.77, WIN) and late 8-11 (83.51), while 5-9 reach 85.30. | [benchmark_100pct_ablations.md](benchmark_100pct_ablations.md), [benchmark_100pct_results.md](benchmark_100pct_results.md) |
| Fusion weights, blur, top-k & byte split? | Fusion 0.4/0.6 (84.39) beats 0.5/0.5 (84.02, EQUIV) and avoids k=25 blur drop (82.56); 40/60 byte split reaches 84.70 at 64 KiB and 85.23 at 128 KiB. | [benchmark_100pct_ablations.md](benchmark_100pct_ablations.md) |
| Hyper-parameter sensitivity & QR control? | tau >= 0.98 stable (84.35-84.40; tau <= 0.95 flips to PCA side); no-QR 84.39; gamma 0..1 stays in 84.26-84.34. | [benchmark_100pct_ablations.md](benchmark_100pct_ablations.md) |
| Cross-backbone side comparison (100% train)? | DINOv2-S/14 full complement fits in 36.76 KiB (82.63 vs 82.73 PCA-FP16), while CLIP and WideResNet-50 prefer the PCA side at 64 KiB. | [benchmark_100pct_results.md](benchmark_100pct_results.md) |
| Bit-width (2/3/4-bit) & orthogonal rotation choice? | At 64 KiB, 4-bit GPTQ (84.39) is EQUIV to 3-bit GPTQ (84.38), Block-Hadamard-256 (84.38), and 3-seed Haar (84.32) while keeping ||Delta||_2 < 1 on 27/27 classes; at 16 KiB, 3-bit (79.80) and 2-bit (80.80) gain columns at higher leakage. | [bits_rotations_dev27.md](bits_rotations_dev27.md) |
| Does GPTQ vs RTN hold on blind Real-IAD (30 classes)? | At 64 KiB, Comp-LDCT-GPTQ4 (89.15) is EQUIV to its FP32 oracle (89.24) and cuts normal energy from 1.75x to 1.11x; at 16 KiB it WINs over Comp-LDCT-RTN4 by +8.00 pp (81.90 vs 73.89, 29/30 classes). | [realiad_gptq4_vs_rtn4.md](realiad_gptq4_vs_rtn4.md) |
| Unified T4 class-switch, decoded VRAM & offline build cost? | On one Tesla T4, Comp-LDCT-GPTQ4 switches in 2.76 ms (1.80 ms without QR) vs 55.25 ms (20x slower) and 1,842.2 vs 486.0 KiB decoded VRAM for RP-PCA-Tight-FP16; pure codec encoding adds 870.98 ms vs 15.85-105.14 s streaming extraction. | [systems_benchmark_t4.md](systems_benchmark_t4.md) |
| Stronger RTN, 10-pass CD, projected Hessian, 16 KiB oracle surpass & low-N? | On Dev-27 (100% train), 1-pass GPTQ WINs against MSE-clip, diag(H)-clip, asymmetric, and group-64 RTN by +4.85 to +8.05 pp at 16 KiB 4-bit and +1.85 to +5.15 pp at 64 KiB 3-bit, is EQUIV to 10-pass CD (78.28 vs 78.37), EQUIV to projected Hessian at 64 KiB (84.41), surpasses the contiguous 16 KiB FP32 oracle via mild leakage into dropped complement directions (strided oracle 81.43), and matches the 64 KiB oracle down to N=10 (83.13 vs 83.12). | [gptq_optimality_dev27.md](gptq_optimality_dev27.md) |
| CPU latency, 1,000-SKU catalog scaling & CPU offline encode cost? | On CPU (4 threads), Comp-LDCT-GPTQ4 switches in 9.59 ms and scores in 7.55 ms (4.8x/4.9x faster than PCA-FP16); across 1,000 SKUs it uses 62.47 MiB vs 1,526.89 MiB and switches at 54.1 sw/s on CPU and 218.0 sw/s on T4 (11.9x faster than RP-PCA-Tight-FP16). | [systems_cpu_multisku.md](systems_cpu_multisku.md) |
| Real-IAD follow-up: DINOv2-S/14, DINOv2-B/14 & DINOv2-G/14 controls? | On Real-IAD (30 classes), DINOv2-S/14 fits its full complement in 36.2 KiB (87.86, EQUIV to PCA-FP16 87.99 at 443.4 KiB; break-even 34 classes vs. STFPM-MNV2, 158 vs. PatchCore-Lite, 615 vs. PaDiM-Lite), and beats RTN4 by +0.86 pp at 16 KiB (WIN, 23/30). On DINOv2-B/14 at 16 KiB (4-bit), GPTQ (81.90) WINs against peak, MSE-clip, diag(H)-clip, and group-64 RTN by +5.20 to +8.00 pp (29-30/30, Holm p < 0.0001), beats 3-bit and 2-bit peak RTN by +25.99 and +33.71 pp (30/30), and at 64 KiB 3-bit GPTQ (89.34) is EQUIV to 4-bit GPTQ (89.15). On DINOv2-G/14 at 64 KiB, GPTQ (90.17) WINs vs. peak RTN4 (88.59, +1.58 pp, 28/30, Holm p < 0.0001) and is EQUIV to its FP32 oracle (90.25, -0.08 pp). | [realiad_followup.md](realiad_followup.md) |
| Dev-27 DINOv2-S/14 16 KiB & full-complement follow-up? | On Dev-27 (100% train), DINOv2-S/14 fits its full complement in 36.8 KiB (82.62, EQUIV to PCA-FP16 82.74 at 441.0 KiB, -0.11 pp), and at 16 KiB (15.8 KiB, 36 cols/scale) reaches 80.97 vs. 80.43 for peak RTN4 (+0.58 pp, 19/27 classes, INCONC after Holm) and 81.20 for its FP32 oracle (-0.21 pp, EQUIV). | [dinov2s_16k_dev27.md](dinov2s_16k_dev27.md) |
| Unified single-run T4 + CPU-4T latency/VRAM & isolated 1,000-SKU RSS? | In one unified run across DINOv2-B/S/G (zero blanks), Comp-LDCT-GPTQ4 @ 64 KiB runs in 54.86 ms on T4 (4.36 ms switch, 1.25 ms score), DINOv2-S in 25.78 ms, and DINOv2-G in 267.20 ms. Isolated child-process RSS Delta across 1,000 SKUs tracks serialized size 1.00x (+62.71 MiB vs. +1531.50 MiB for PCA-FP16) at 62.4 sw/s (CPU-4T) and 225.2 sw/s (T4). | [systems_unified_table8.md](systems_unified_table8.md) |

- Kept strictly separate from Stage 0-9; all 86 Kaggle arms + 17 paired bootstrap / class-level contrasts + Drive sensitivity & cross-backbone runs are consolidated into [benchmark_100pct_results.md](benchmark_100pct_results.md) and [benchmark_100pct_ablations.md](benchmark_100pct_ablations.md).

## Notes

- Every number above is recomputed from `data/` by `scripts/build_results.py`.
