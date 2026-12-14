# External datasets at 64 KiB (frozen Dev-27 recipes): AUPRO@5 (%)

| Method | MPDD | MVTec LOCO | LOCO structural | MVTec AD 2 (public) | KolektorSDD2 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ | 87.47 | 42.28 | 78.29 | 40.13 | 94.62 |
| Comp-INT8 ★ | 86.02 | 42.51 | 76.68 | 37.19 | 94.38 |
| Comp-LDCT-GPTQ4 ★ (784 only) | 85.85 | 40.00 | 76.05 | 43.62 | 93.14 |
| PCA-LDCT-GPTQ4 | 76.55 | 37.28 | 69.93 | 44.75 | 93.61 |
| PCA-LDCT-Clip4 | 77.32 | 37.49 | 70.46 | 44.86 | 93.67 |
| RP-PCA-Tight-FP16 | 84.17 | 39.56 | 74.44 | 42.47 | 93.92 |
| RP-PCA-FP16 | 81.01 | 37.41 | 71.20 | 43.69 | 91.54 |
| Coreset-PQ16-1NN | 66.37 | 19.77 | 47.95 | 24.16 | 89.78 |
| Coreset-INT8-1NN | 58.29 | 17.69 | 43.88 | 21.89 | 85.09 |
| PCA-FP16 full rank (reference) | 87.88 | 42.20 | 78.39 | 42.94 | 94.35 |

- Mean over the classes of each dataset; no hyper-parameter was re-tuned on these sets.
- KolektorSDD2 was pre-registered (lock file written before inference).
- On MVTec AD 2 public the PCA-side banks lead on AUPRO@5 while Comp-LDCT-GPTQ4 leads on Pixel AP (see external_all.csv); docs/RESULTS.md explains this 'detector shift'.
- Empty cell = not run for that dataset.
