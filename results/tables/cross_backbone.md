# Other backbones and DINOv2 depths (Dev-27): AUPRO@5 (%)

| Backbone | PCA-FP16 full | Comp-LDCT-GPTQ4 ★ @64 KiB | Comp-LDCT-RTN4 @64 KiB | PCA-LDCT-Clip4 @64 KiB | Comp-LDCT-GPTQ4 ★ @32 KiB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DINOv2-B/14-reg4, blocks 1-4 | 68.17 | 67.95 | 59.95 | 57.59 |  |
| DINOv2-B/14-reg4, blocks 5-8 | 84.07 | 83.28 | 82.59 | 81.10 |  |
| DINOv2-B/14-reg4, blocks 8-11 | 82.48 | 82.63 | 81.87 | 80.43 |  |
| DINOv2-S/14-reg4 | 81.77 |  |  |  | 81.60 |
| WideResNet-50 | 58.19 | 51.90 | 47.05 | 57.12 |  |
| CLIP ViT-B/16 | 63.92 | 63.93 | 64.29 | 65.00 |  |

- The paper's setting is DINOv2-B/14-reg4, blocks 5-8, two scales.
- The DINOv2-B/14-reg4, blocks 5-8 row comes from the Stage 8B block-depth run (83.28 / 82.59 at 64 KiB), which differs by 0.01 / 0.08 pp from Stage 8 Table 8 (83.27 / 82.67 in dev27_64k.md) due to separate L4 run variance.
- On WRN50 and CLIP the PCA side wins at 64 KiB: the complement trick is specific to backbones whose normal patches fill most of the feature space (DINOv2).
- DINOv2-S/14 rows come from the Stage 8 S/14 run (64 KiB not run there; 32 KiB shown). The Stage 3 S/14 run at 64 KiB (Comp-INT8, Comp-DCT2D-RTN4, PCA-INT8) is in dinov2_s14_stage3.csv; bootstrap contrasts for these backbones and DINOv2 depths are in cross_backbone_contrasts.csv.
- Empty cell = not run.
