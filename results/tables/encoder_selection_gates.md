# Stage 7 pre-registered promotion gates for a new INT4 codec

| Gate | Comp-LDCT-Clip4 | Comp-LDCT-GPTQ4 ★ |
| :--- | ---: | ---: |
| 64 KiB: AUPRO@5 gain over Comp-DCT2D-RTN4 >= +0.30 pp | FAIL | pass |
| 64 KiB: Bonferroni 97.5 % CI of that gain above 0 | pass | pass |
| 64 KiB: MVTec AD part not worse by more than 0.20 pp | pass | pass |
| 64 KiB: VisA part not worse by more than 0.20 pp | pass | pass |
| 128 KiB: not worse by more than 0.10 pp | pass | pass |
| full rank: CI lower bound vs Comp-DCT2D-RTN4 >= -0.10 pp | pass | pass |
| full rank: within 0.50 pp of PCA-FP16 | pass | pass |
| 64 KiB: Small-AUPRO@5 drop <= 0.30 pp | pass | pass |
| 64 KiB: Pixel AP drop <= 0.30 pp | pass | pass |
| decoded basis well conditioned (sigma_min >= 0.50) | pass | pass |
| no rank-deficient bank | pass | pass |
| all scores finite | pass | pass |
| 0 extra bytes vs Comp-DCT2D-RTN4 | pass | pass |
| every bank under its byte cap | pass | pass |
| passes every gate | no | yes |

- Decision: Comp-LDCT-GPTQ4 ★ was promoted; candidates were compared with the first INT4 codec (Comp-DCT2D-RTN4). Gates were written before the Dev-27 run (protocol sc203-stage7-v3.1).
