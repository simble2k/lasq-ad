# Post-QR leakage: the error bound (Theorem M3) and how much energy each INT4 codec leaks (Stage 8)

| Method | Variant | Budget | Bound holds | Energy ratio on build normals | on test normals |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Comp-LDCT-GPTQ4 ★ | - | 64 KiB | 54/54 | 1.107 | 1.101 |
| Comp-LDCT-GPTQ4 ★ | Hessian off-diagonal x0.5 | 64 KiB | 54/54 | 1.174 | 1.165 |
| Comp-LDCT-Clip4 | diag(H)-weighted clip | 64 KiB | 54/54 | 1.504 | 1.472 |
| Comp-LDCT-RTN4 | - | 64 KiB | 54/54 | 1.751 | 1.702 |
| Comp-DCT2D-RTN4 | - | 64 KiB | 54/54 | 1.769 | 1.722 |
| Comp-RTN4 | - | 64 KiB | 54/54 | 4.437 | 4.222 |
| Comp-LDCT-GPTQ4 ★ | - | full rank | 54/54 | 1.062 | 1.059 |
| Comp-LDCT-GPTQ4 ★ | Hessian off-diagonal x0.5 | full rank | 54/54 | 1.108 | 1.103 |
| Comp-LDCT-Clip4 | diag(H)-weighted clip | full rank | 54/54 | 1.321 | 1.304 |
| Comp-LDCT-RTN4 | - | full rank | 54/54 | 1.479 | 1.452 |
| Comp-DCT2D-RTN4 | - | full rank | 54/54 | 1.487 | 1.461 |
| Comp-RTN4 | - | full rank | 54/54 | 2.218 | 2.152 |

- Bound holds in 648/648 Dev-27 (DINOv2-B/14, blocks 5-8) class x codec x budget x scale cases included in data/ (the original Stage 8B cross-backbone and DINOv2-depth diagnostics add 648 more cases for 1,296/1,296 total).
- Energy ratio = complement energy of normal patches after decoding / before (1 = no leakage). The covariance-aware GPTQ codec leaks least; build and test normals agree, so it does not overfit.
