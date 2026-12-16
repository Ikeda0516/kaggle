# exp/2026-11-20

2026-11-20 に書いた実験のスクリプト（4 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-20.md にある。

| ファイル | 中身 |
|---|---|
| [env_mspred.sh](env_mspred.sh) | 11-20 H-ICEFT: the training environment for ms-pred (installs packages only; no ms-pred code runs here) |
| [gl_pairs.py](gl_pairs.py) | 11-20 H-ICEFT: GLACIER isomer-pair accuracy (chain rank 1 vs 2, same formula, answer among them) for several score files. |
| [icew.py](icew.py) | 11-20 H-ICEW (PLAN.md): extra weight on ICE/GL inside same-formula groups of the chain's final 25 (slots kept). |
| [top2_judge.py](top2_judge.py) | 11-20 H-TOP2 (PLAN.md): swap the chain's rank 1 with rank 2/3 when they are isomers (same formula) and FLARE prefers the lower one by > theta. theta and the mo… |
