# Why ClassF1 is not reported on MVTec AD 2 (audit on the public split)

| Bank | Good images flagged (%) | Defective images flagged (%) | ClassF1 | ClassF1 if everything is flagged | SegF1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-INT8 ★ @ 256 KiB | 100.00 | 100.00 | 79.42 | 79.42 | 17.97 |
| Comp-LDCT-GPTQ4 ★ @ 64 KiB | 98.12 | 100.00 | 79.65 | 79.42 | 18.11 |

- The benchmark's pixel threshold flags almost every normal image, so ClassF1 is within 0.25 pp of a detector that flags everything; it says nothing about the bank. AU-PRO@0.05 and SegF1 are reported instead.
- Exact value for Comp-LDCT-GPTQ4 good images flagged is 98.125% (shown as 98.12 under round-half-to-even; 98.13 under half-up).
