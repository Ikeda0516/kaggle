# exp/2026-11-23

2026-11-23 に書いた実験のスクリプト（6 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-23.md にある。

| ファイル | 中身 |
|---|---|
| [cmp505.py](cmp505.py) | 11-23: the 0.505 public notebook vs the base chain on the CV sets cv2a/cv2b: per-molecule RR difference, bootstrap SE, by set. |
| [cmp505v498.py](cmp505v498.py) | 11-23: the 0.505 public notebook vs the 0.498 one on the CV sets cv2a/cv2b: per-molecule RR difference, bootstrap SE, by set. |
| [cmpfuse.py](cmpfuse.py) | 11-23: the fused list (fuse_k10) vs the base chain on the CV sets cv2a/cv2b: per-molecule RR difference, bootstrap SE, by set. |
| [fuse.py](fuse.py) | 11-23 H-FUSE (PLAN.md): reciprocal-rank fusion of two submission files (rank lists of SMILES joined by ';'), merged by the metric key. usage: fuse.py A.csv B.c… |
| [lane_505.sh](lane_505.sh) | 11-23 H-505 (PLAN.md): the 0.505 public notebook (kozykappa/casmi26-lb-0-505, exp/2026-11-23/r505.ipynb) unchanged in |
| r505.ipynb（公開版では省いた: 公開ノートの写し） | NPX (added): learned natural-product likeness |
