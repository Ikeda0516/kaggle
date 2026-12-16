# exp/2026-12-07

2026-12-07 に書いた実験のスクリプト（7 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-12-07.md にある。

| ファイル | 中身 |
|---|---|
| [fiora_box.sh](fiora_box.sh) | 12-07 H-ISO: FIORA-OS cosines for one CV set in the box (exp/2026-12-07/fiora_run.py). usage: fiora_box.sh SET GPU |
| [fiora_cell.py](fiora_cell.py) | ---- CASMI own post-processing: H-ISO (PLAN.md 12-07) = FIORA-OS v1.0.0 re-orders same-formula candidates of submission.csv ---- |
| [fiora_run.py](fiora_run.py) | 12-07 H-ISO: FIORA-OS v1.0.0 cosines for the same-formula candidates of a list (runs INSIDE tools/dbox.sh's box). |
| [fiso.py](fiso.py) | 12-07 H-ISO (PLAN.md): re-order same-formula candidates of n523's final list by FIORA-OS cosines; tune chooses, hold is read once. |
| [isohead.py](isohead.py) | 12-07 (R-065): headroom of the forward-model isomer step in n523. |
| [isoprior.py](isoprior.py) | 12-07 H-ISOPRIOR (PLAN.md): re-order same-formula candidates of n523's final list by a documentation / natural-product prior. |
| [p5src.py](p5src.py) | 12-07 (R-065, Discussion 764763): can Trust CV see what P5 is for? |
