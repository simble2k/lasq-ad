# Ablations and robustness: question -> answer -> table

| Question | Short answer (Dev-27 unless stated) | Tables |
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

- Every number above is computed from data/ by scripts/build_results.py.
