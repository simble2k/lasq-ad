# Pre-registered hypotheses H1 / H2 / H4 (Stage 1, Dev-27)

| Hyp. | A | B | A: AUPRO@5 (size) | B: AUPRO@5 (size) | A - B (pp) | 95% CI | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | Comp-INT8 ★ @ full rank | PCA-INT8 @ full rank | 84.06 (308 KiB) | 84.06 (855 KiB) | -0.001 | [-0.009, 0.007] | EQUIV |
| H1 | Comp-INT8 ★ @ full rank | PCA-FP16 @ full rank | 84.06 (308 KiB) | 84.07 (1701 KiB) | -0.004 | [-0.009, 0.001] | EQUIV |
| H4 | Comp-DCT2D-RTN4 @ full rank | PCA-FP16 @ full rank | 83.66 (156 KiB) | 84.07 (1701 KiB) | -0.413 | [-0.501, -0.328] | INCONC |
| H4 | Comp-DCT2D-RTN4 @ full rank | Comp-RTN4 @ full rank | 83.66 (156 KiB) | 82.73 (156 KiB) | 0.931 | [0.714, 1.151] | WIN |
| H4 | Comp-DCT2D-RTN4 @ full rank | Comp-INT8 ★ @ full rank | 83.66 (156 KiB) | 84.06 (308 KiB) | -0.409 | [-0.496, -0.324] | EQUIV |
| H2 | Comp-INT8 ★ @ 256 KiB | PCA-INT8 @ 256 KiB | 83.93 (252 KiB) | 83.11 (255 KiB) | 0.836 | [0.611, 1.062] | WIN |
| H2 | Comp-INT8 ★ @ 128 KiB | PCA-INT8 @ 128 KiB | 83.35 (127 KiB) | 81.36 (127 KiB) | 2.014 | [1.592, 2.437] | WIN |
| H2 | Comp-INT8 ★ @ 64 KiB | PCA-INT8 @ 64 KiB | 81.59 (64 KiB) | 77.75 (64 KiB) | 3.889 | [3.211, 4.564] | WIN |
| H2 | Comp-INT8 ★ @ 512 KiB | PCA-INT8 @ 512 KiB | 84.06 (308 KiB) | 83.82 (512 KiB) | 0.248 | [0.117, 0.382] | EQUIV |
| H4 | Comp-DCT2D-RTN4 @ 128 KiB | PCA-INT8 @ 128 KiB | 83.56 (126 KiB) | 81.36 (127 KiB) | 2.212 | [1.891, 2.531] | WIN |
| H4 | Comp-DCT2D-RTN4 @ 128 KiB | Comp-RTN4 @ 128 KiB | 83.56 (126 KiB) | 82.17 (126 KiB) | 1.391 | [1.125, 1.664] | WIN |
| H4 | Comp-DCT2D-RTN4 @ 256 KiB | PCA-INT8 @ 256 KiB | 83.66 (156 KiB) | 83.11 (255 KiB) | 0.558 | [0.361, 0.751] | INCONC |
| H4 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-INT8 ★ @ 64 KiB | 82.69 (64 KiB) | 81.59 (64 KiB) | 1.063 | [0.690, 1.443] | WIN |
| H4 | Comp-DCT2D-RTN4 @ 64 KiB | Comp-RTN4 @ 64 KiB | 82.69 (64 KiB) | 77.25 (64 KiB) | 5.434 | [4.900, 5.978] | WIN |

- H1: at full rank, storing the complement in INT8 loses nothing against the PCA side.
- H2: under hard byte caps the complement keeps more useful directions than the PCA side.
- H4: a rotation before INT4 rounding (here the 2D DCT) is what makes 4-bit storage work.
- Stage 1 predates Comp-LDCT-GPTQ4; its successors are in dev27_64k.md. Values: equal-dataset macro, %.
- Delta = bootstrap mean of paired differences (may differ by ~0.01 pp from A - B of the rounded means).
