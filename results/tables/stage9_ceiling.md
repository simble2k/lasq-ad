# Is there room left above the proposed INT4 codec? Quantization ceiling (Stage 9, Dev-27, AUPRO@5)

| Budget | Comp-INT8 ★ | Comp-LDCT-RTN4 | Comp-LDCT-GPTQ4 ★ | Comp-FP32 oracle (same columns) | Headroom: oracle - GPTQ4 (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 16 KiB | 67.23 | 70.33 | 76.80 | 76.55 | -0.254 |
| 32 KiB | 77.29 | 79.82 | 81.24 | 81.42 | +0.184 |
| 64 KiB | 81.56 | 82.71 | 83.21 | 83.35 | +0.145 |
| 128 KiB | 83.34 | 83.52 | 83.82 | 83.92 | +0.097 |

- The oracle keeps exactly the same complement columns unquantized, so the headroom is the most any better 4-bit quantizer could gain at that budget. It is below 0.2 pp everywhere: the remaining loss at small budgets comes from keeping fewer columns, not from 4-bit rounding.
- Separate Stage 9 run (L4, batch 8); values differ from Table 8 by < 0.1 pp.
