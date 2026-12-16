# exp/2026-11-19

2026-11-19 に書いた実験のスクリプト（5 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-19.md にある。

| ファイル | 中身 |
|---|---|
| [base_run.sh](base_run.sh) | Run the public 0.492 pipeline UNCHANGED in the keyless box on DL-BoxII (11-16; what it needs: research/kaggle/20261116-base-runtime.md). |
| [build_np2b.py](build_np2b.py) | 11-19 H-NP2b (PLAN.md): natural-product query sets that no public model has seen, for the chain CV and for our own pipeline. |
| [lane_np2.sh](lane_np2.sh) | 11-19 H-NP2 (PLAN.md): the 0.492 chain unchanged on one CV set, with MassBank and extlib replaced by copies without that set's A2 structures |
| [lane_np2b.sh](lane_np2b.sh) | 11-19 H-NP2b (PLAN.md): the 0.492 chain unchanged on np2b_comp (MassBank natural products unseen by public models; exp/2026-11-19/build_np2b.py) |
| [np2_filter.py](np2_filter.py) | 11-19 H-NP2 (PLAN.md): copies of the chain's spectral libraries without the A2 structures of one chain-CV set, so that for the chain A2 becomes "a natural prod… |
