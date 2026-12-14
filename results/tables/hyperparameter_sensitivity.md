# Are the numbers tuned? Sensitivity of the 64 KiB INT4 bank (Dev-27)

| Parameter | Setting | Bank | KiB | AUPRO@5 | Small-AUPRO@5 | Pixel AP | I-AUROC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPTQ damping gamma | 0 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.32 | 81.88 | 56.44 | 97.35 |
| GPTQ damping gamma | 0.0001 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.70 | 56.48 | 97.30 |
| GPTQ damping gamma | 0.001 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.34 | 81.78 | 56.49 | 97.35 |
| GPTQ damping gamma | 0.01 (default) | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.41 | 97.44 |
| GPTQ damping gamma | 0.1 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.29 | 81.76 | 56.39 | 97.37 |
| GPTQ damping gamma | 1 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.18 | 81.65 | 56.31 | 97.30 |
| GPTQ row order | desc (default) | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.41 | 97.44 |
| GPTQ row order | natural | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.22 | 81.65 | 56.40 | 97.33 |
| GPTQ row order | asc | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.30 | 81.86 | 56.47 | 97.36 |
| variance threshold tau | 0.9 (complement stored for 0 % of class-scales) | Adapt-LDCT-GPTQ4 | 63.96 | 80.85 | 80.12 | 49.91 | 95.40 |
| variance threshold tau | 0.95 (complement stored for 2 % of class-scales) | Adapt-LDCT-GPTQ4 | 63.96 | 80.74 | 80.11 | 49.78 | 95.35 |
| variance threshold tau | 0.98 (complement stored for 96 % of class-scales) | Adapt-LDCT-GPTQ4 | 63.97 | 83.12 | 81.57 | 56.06 | 97.28 |
| variance threshold tau | 0.99 (default) | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.41 | 97.44 |
| variance threshold tau | 0.995 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.41 | 97.44 |
| post-processing | no blur, fusion 0.4/0.6 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.29 | 81.85 | 56.22 | 97.43 |
| post-processing | box blur 3x3, fusion 0.4/0.6 | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.42 | 97.44 |
| post-processing | Gaussian blur k=3 sigma=4, fusion 0.4/0.6 (default) | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.41 | 97.44 |
| post-processing | Gaussian blur k=3 sigma=4, fusion 0.5/0.5 | Comp-LDCT-GPTQ4 ★ | 63.97 | 82.88 | 80.97 | 55.99 | 97.46 |
| post-processing | true Gaussian blur k=25 sigma=4, fusion 0.4/0.6 | Comp-LDCT-GPTQ4 ★ | 63.97 | 80.87 | 77.01 | 55.91 | 97.33 |
| post-processing | image score = mean of top 0.5 % pixels (default 1 %) | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.41 | 97.27 |
| post-processing | image score = mean of top 2 % pixels (default 1 %) | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.41 | 97.36 |
| input scales | 392 + 518 px | Comp-LDCT-GPTQ4 ★ | 63.97 | 81.58 | 78.55 | 54.56 | 97.37 |
| input scales | 392 + 784 px (default) | Comp-LDCT-GPTQ4 ★ | 63.97 | 83.27 | 81.66 | 56.41 | 97.44 |

- Each block changes one setting and keeps the others at their defaults; values are equal-dataset macros (%).
- tau <= 0.95: the PCA subspace that explains tau of the variance becomes smaller than its complement, so the adaptive rule stores the PCA side (named Adapt-LDCT-GPTQ4) and accuracy drops to the PCA-side level. At 0.98 the complement is stored for 96 % of class-scales; from 0.99 for all, and the result is stable.
- All defaults were fixed before Stage 8. Other methods and the full-rank budget are in hyperparameter_sensitivity.csv.
- The 392 + 784 px row is the Stage 8 Table 8 run; the other rows come from separate Stage 8 runs of the same bank.
