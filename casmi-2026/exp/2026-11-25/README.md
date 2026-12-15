# exp/2026-11-25

2026-11-25 に書いた実験のスクリプト（16 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-25.md にある。

| ファイル | 中身 |
|---|---|
| [build_np3.py](build_np3.py) | 11-25 E-32+ (PLAN.md): np3, a larger natural-product CV set (target 500 structures) from the public spectral libraries the chain mounts (Kaggle datasets taeyan… |
| [clean_np3.py](clean_np3.py) | 11-25 E-32+ (PLAN.md): clean np3 after exp/2026-11-25/build_np3.py. The public libraries hold spectra the hidden test cannot contain (the test is timsTOF, 10 a… |
| [fetch_ev.sh](fetch_ev.sh) | 11-25 H-STACK external check: copy the 0.505 chain's evidence of a finished multi-arm run (base arm) on DL-BoxII to work/chain/ev |
| [flcmp.py](flcmp.py) | 11-25 H-PC3D-2: paired per-molecule RR of two FLARE tags' reranks of fr10k_wide_nobce_e8 (sets A, C; lambda picked on B by tag a's best). |
| [get509.sh](get509.sh) | 11-25 H-509 (PLAN.md): the 4 inputs of the 0.509 public notebook that the box lacks: download the zips here (never opened here), |
| [lane_505n.sh](lane_505n.sh) | 11-25 E-32+ (PLAN.md): the 0.505 public notebook (exp/2026-11-23/r505.ipynb, md5 f6993570) unchanged in the box on one CV set (np3), as |
| [lane_509.sh](lane_509.sh) | 11-25 H-509 (PLAN.md): the 0.509 public notebook (ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products v3, exp/2026-11-25/r509.ipynb, |
| [ma505_r2.tsv](ma505_r2.tsv) | data table (7 lines) |
| [ma_judge.py](ma_judge.py) | 11-25 H-MULTIARM-1 judge: each arm vs the same run's base arm, paired per molecule over the sets present (cv2a, cv2b, np2b2f). usage: ma_judge.py TAG [TAG...] … |
| [np_pool.py](np_pool.py) | 11-25 E-32+ (PLAN.md) step 1: how many natural-product structures with MS2 in the public libraries the chain already mounts (Kaggle datasets: GNPS full, extlib… |
| r509.ipynb（公開版では省いた: 公開ノートの写し） | CASMI26 ｜ LB 0.509 ｜ 47.7M virtual natural products |
| [rescore_509.sh](rescore_509.sh) | 11-26: r509_cv2b started (side g2) with the old lane_509.sh whose answers name A was inside a comment, so its scoring step fails. |
| [side_runner.sh](side_runner.sh) | 11-25 (user: 「4つのGPUを持てあますことなく使い続けてください」): a SECOND job stream on one DL-BoxII GPU, next to the worker's job, for |
| [stack_np3.sh](stack_np3.sh) | 11-25 E-32+ / H-STACK external check 2: after the local r505n_np3 lane, copy its evidence and score H-STACK (trained on cv2a+cv2b) on np3 once. |
| [stack_train.py](stack_train.py) | 11-25 H-STACK-SUB (PLAN.md): fit the EXP-082 stacker (formula mode, 5 seeds 10..14) on ALL 700 cv2a+cv2b molecules and save it as JSON (features in order, trai… |
| [wait_hy.sh](wait_hy.sh) | 11-25 H-PC3D-2: when hy_d384_ft2's chainrank outputs arrive (feeder sync), compare its rerank with gft and run the stack with its 2 features |
