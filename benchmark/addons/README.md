# Add-ons and deviations from the frozen protocol

This copy keeps the add-ons themselves (`stfpm_official.py`, `realiad_extra.py`, `extra_parts.json`); the Kaggle notebook
builders mentioned below (`build_cell*.py`, `build_extra_kaggle.py`, `kaggle_cell*.py`) are not included.

## STFPM correction (2026-12-13)

`stfpm_mbv2` in `harness/` uses anomalib's optimizer settings (weight decay 1e-3) and keeps the last epoch. The original code
(github.com/gdwang08/STFPM, `main.py`) uses weight decay 1e-4 and picks the epoch with the lowest error on 20% held-out normal training images;
the PaSTe paper (arXiv 2410.11591) says it keeps the original settings. `stfpm_official.py` follows the original code with PaSTe's MobileNetV2 layers (4, 7, 10) at 224 px.

Disclosure: the mistake was found after the Real-IAD results of part 1 (including STFPM) had been seen. The correction was taken from the official
code, not tuned, and was checked only on MVTec AD. It raises a competitor's score. It is applied to all 57 classes, so no old `stfpm_mbv2` number is reported.

MVTec AD check, image AUROC with seeds 0 / 1 (published PaSTe table, layers 4-7-10): pill 95.2 / 94.5 (93.5), toothbrush 85.3 / 85.3 (88.3),
cable 91.9 / 92.0 (90.3), carpet 97.0 / 97.3 (90.9), screw 67.7 / 68.3 (52.0).

- `build_cell.py` packs `stfpm_official.py` and `kaggle_cell.py` into one line (`kaggle_cell_oneline.txt`), pasted after cell 3 of the Kaggle notebook.
- Output: `ketqua_stfpm.zip`. Merge: `python scripts/merge_results.py <3 part zips> ketqua_stfpm.zip` (old `stfpm_mbv2` files are skipped automatically).
- The harness code id stays `dbe3cac3c36a`; each result stores the add-on's own hash under `deviations`.

Final run (2026-12-14, T4, seed 0, 57/57 ok): MVTec AD mean image AUROC 92.4 (published 89.6), pixel AUROC 96.6 (published 95.5). Our re-run is 2.8 points above the paper, so it does not understate STFPM.

## Extra Real-IAD runs (2026-12-15, four parts)

Added after the 30-class Real-IAD results had been seen, to answer three questions a reviewer will ask; nothing here changes the locked
model or the primary test.

1. `realiad_extra.py` extracts the DINOv2-B tokens of our model once per class and scores, on the same tokens:
   `ours_s2_64k` (parity with the harness run), `pca_fp16_top_full` (uncompressed, same backbone), `pca_ldct_gptq4_64k`,
   `rp_pca_tight_fp16_64k`, `coreset_pq16_64k` (the Stage 8 / 8c same-feature baselines, team code called as is, seed fixed at 20308)
   and `local_subspace_b_s0/1/2`. Output: `extra/realiad/<cls>.json`.
2. Seeds 1 and 2 of the seeded competitors through the unchanged harness (`harness.suite --seeds`): PatchCore WRN50 1%, PatchCore-Edge,
   PatchCore-Lite (paper formula), PaDiM-Edge, PaDiM-Lite. AnomalyDINO (full bank) and SubspaceAD have no random step.
3. Seeds 1 and 2 of `stfpm_mbv2_official` (the same add-on file, sha `9cb849e0d5dd`).

Local check (RTX 5070 Laptop, MVTec AD bottle): `ours_s2_64k` 82.12 and `local_subspace_b_s0` 81.17 equal the harness runs on the same GPU
to the last digit; `pca_fp16_top_full` 82.90 equals the ablation arm. LocalSubspace moves by several points between GPUs and seeds
(bottle seed 0: 76.89 on T4, 81.17 on the laptop), which is why its seeds are worth running.

- Parts: `extra_parts.json`, balanced on measured T4 times (about 12 GPU hours each, about 6 hours on Kaggle's two T4).
- Notebooks: `python addons/build_extra_kaggle.py` -> `colab/kaggle/SC203_Them{1..4}_Kaggle.ipynb`; output `ketqua_them{n}.zip`.
