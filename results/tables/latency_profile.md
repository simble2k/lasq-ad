# Switching product types: bank load and scoring time (median, ms)

| Device | Method | Budget | KiB | Load (incl. QR) | QR only | Score (precomputed features) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | Comp-INT8 ★ | 256 KiB | 249.91 | 8.76 | 8.27 | 6.28 |
| CPU | Comp-LDCT-GPTQ4 ★ | 64 KiB | 63.97 | 5.73 | 2.69 | 5.12 |
| CPU | Comp-LDCT-GPTQ4 ★ | full rank | 165.44 | 17.82 | 13.71 | 7.21 |
| CPU | PCA-FP16 | full rank | 1663.79 | 26.32 | 25.39 | 17.51 |
| GPU (NVIDIA L4) | Comp-INT8 ★ | 256 KiB | 249.91 | 2.58 | 1.58 | 4.73 |
| GPU (NVIDIA L4) | Comp-LDCT-GPTQ4 ★ | 64 KiB | 63.97 | 2.58 | 0.82 | 4.81 |
| GPU (NVIDIA L4) | Comp-LDCT-GPTQ4 ★ | full rank | 165.44 | 3.91 | 2.06 | 4.83 |
| GPU (NVIDIA L4) | PCA-FP16 | full rank | 1663.79 | 6.96 | 5.06 | 5.05 |

- Stage 8 profile over 6 Dev-27 classes (mvtec_ad: bottle, cable, screw; visa: candle, macaroni2, pcb3); scoring excludes the shared DINOv2 forward pass.
- Stage 3 end-to-end L4 latency (44-58 ms/image incl. backbone, ~234 MiB peak VRAM) is in latency_l4_stage3.csv.
