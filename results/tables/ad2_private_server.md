# MVTec AD 2 hidden test sets (official evaluation server)

| Method | Bank KiB | Split | AU-PRO@0.05 | SegF1 | Submitted |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-INT8 ★ | 248.90 | test_private | 56.08 | 25.17 | 2026-12-06 |
| Comp-INT8 ★ | 248.90 | test_private_mixed | 47.35 | 15.51 | 2026-12-06 |
| Comp-LDCT-GPTQ4 ★ | 63.97 | test_private | 54.55 | 25.07 | 2026-12-09 |
| Comp-LDCT-GPTQ4 ★ | 63.97 | test_private_mixed | 45.83 | 15.22 | 2026-12-09 |

- Scores returned by the official MVTec AD 2 server on the private (hidden) splits.
- Comp-LDCT-GPTQ4 uses 3.89x fewer bytes than Comp-INT8 and loses ~1.5 pp AU-PRO.
- ClassF1 is intentionally not reported: a public-split audit showed the pixel threshold flags almost every normal image, so ClassF1 sits at the 'flag everything' level for both banks (see docs/RESULTS.md).
