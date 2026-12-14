# Stage 9 pilot: can a smarter INT4 optimiser beat GPTQ? (8 hardest classes, AUPRO@5)

| Method | 16 KiB | 32 KiB | 64 KiB | Extra encode time @64 KiB (ms, p95) |
| :--- | ---: | ---: | ---: | ---: |
| Comp-FP32 (oracle) | 73.98 | 81.43 | 83.62 |  |
| Comp-LDCT-ProjGPTQ4 | 74.74 | 81.43 | 83.40 | 0 |
| Comp-LDCT-DPLO4 | 74.37 | 81.08 | 83.29 | 12293 |
| Comp-LDCT-DPLO4 (initialised from RTN codes) | 74.77 | 80.80 | 83.32 | 13150 |
| Comp-LDCT-CD4 | 74.15 | 81.09 | 83.29 | 11545 |
| Comp-LDCT-GPTQ4 ★ | 74.17 | 80.93 | 83.26 | 0 |
| Comp-LDCT-RTN4 | 67.05 | 78.80 | 82.26 | 0 |
| Comp-LDCT-Clip4 | 67.00 | 79.17 | 82.92 | 0 |

- Pilot-8 = the 8 classes with the largest headroom (mvtec_ad: screw, hazelnut, pill, toothbrush; visa: pcb4, macaroni2, cashew, pcb3), so gains here are an upper bound.
- Comp-LDCT-DPLO4 optimises the post-QR leakage directly but adds ~12 s per class for +0.03 pp at 64 KiB; Comp-LDCT-ProjGPTQ4 is free and best on this pilot, but was not run on all classes or holdouts. Neither replaces Comp-LDCT-GPTQ4.
- Solver and stability variants of Comp-LDCT-DPLO4 are in stage9_pilot.csv (variant column).
