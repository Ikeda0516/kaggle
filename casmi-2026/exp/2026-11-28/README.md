# exp/2026-11-28

2026-11-28 に書いた実験のスクリプト（20 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-28.md にある。

| ファイル | 中身 |
|---|---|
| [arms_p5.py](arms_p5.py) | 11-28 H-COMBO (PLAN.md): each arm of a multi-arm run (base, c, cx1, cx2, ...) alone and with tools/p5drop.py on top, scored per molecule. Inputs: work/chain/ma… |
| [auto_report.py](auto_report.py) | 11-28 (PLAN.md, the 11/30-12/3 autopilot): the final-pick candidates on every CV set with chain runs of both families, in Trust CV v4 (class prior 0.20 / 0.45 … |
| [build_b1n.py](build_b1n.py) | 11-28 Trust CV v3 (3c) H-B1N (PLAN.md): a chain-CV set of FINDABLE answers that are in NO natural-product table (class-1-like): train structures outside casmi-… |
| [build_evx.py](build_evx.py) | 11-28 H-CONTRAST-V3 run 2: one leak-free train for the agent box (AGENT_COMP=evx_comp): b1n_comp's train (the chain's train without b1n's (structure, query lib… |
| [combo_arms.py](combo_arms.py) | 11-28 H-COMBO (PLAN.md): the chain-setting arms of one multi-arm run (base, c, cx1, cx2) alone and with the contrastive re-rank on top (tools/contrast.py, keep… |
| [combo_eval.py](combo_eval.py) | 11-28 H-COMBO-POST (PLAN.md): on each CV set, the 0.505 chain's list -> H-STACK (the submitted cell, weights unchanged; v3check's staging) -> the contrastive r… |
| [ct_decomp.py](ct_decomp.py) | 11-28 H-CONTRAST-SUB decomposition: how much of the research run's gain (drop mode) comes from dropping the candidates the chain added after scoring (not in ne… |
| [ct_eval.py](ct_eval.py) | 11-28 H-CONTRAST-SUB (PLAN.md): the keyed-side check of tools/contrast.py. For each CV set, apply a trained model to the 0.505 chain's list (work/chain/sub_<TA… |
| [lane_lf3_multi.sh](lane_lf3_multi.sh) | 11-28 H-COMBO-ARMS (PLAN.md): the 0.505 notebook with many post-processing arms (tools/multiarm.py, as exp/2026-11-24/lane_multi.sh) on the |
| [lane_lf3_multi509.sh](lane_lf3_multi509.sh) | 11-28 H-510CV (PLAN.md): the 0.509 notebook (exp/2026-11-25/r509.ipynb, scorers v1 v80 v2 x1full) with many post-processing arms (tools/multiarm.py, as exp/202… |
| [lane_multi509.sh](lane_multi509.sh) | 11-28 (PLAN.md H-510CV, copy of exp/2026-11-24/lane_multi.sh for the 0.509 notebook exp/2026-11-25/r509.ipynb and its datasets): the 0.509 notebook with many p… |
| [ma505_r5.tsv](ma505_r5.tsv) | data table (4 lines) |
| [ma505_r6.tsv](ma505_r6.tsv) | data table (2 lines) |
| [ma509_r1.tsv](ma509_r1.tsv) | data table (3 lines) |
| [ma509_r2.tsv](ma509_r2.tsv) | data table (4 lines) |
| [post_arms.sh](post_arms.sh) | 11-28 (PLAN.md 登録 H-TRIP): after a multi-arm chain run (lane_multi.sh / lane_multi509.sh / lane_lf3_multi*.sh) on DL-BoxII: wait (<= WAIT_H |
| [rescore_arms.sh](rescore_arms.sh) | 11-28: the scoring tail of exp/2026-11-24/lane_multi.sh (and lane_multi509.sh) for a multi-arm run whose lane stopped at the answers-file |
| [restore_local_in.sh](restore_local_in.sh) | 11-28 (user 11-28「今まで、C:などの空きが不十分でできなかったことがあれば、空きを作って実行してください。」): bring back to the local |
| [tcv4.py](tcv4.py) | 11-28 Trust CV v4 main number (PLAN.md 14:43): class prior 0.20 / 0.45 / 0.35, NP layers weighted inside each class. Input: a per-molecule parquet with columns… |
| [wait_submit_ct.sh](wait_submit_ct.sh) | 11-28 H-CONTRAST-PUB (PLAN.md 13:03): wait for each kernel's run on Kaggle, count today's (UTC) submissions, submit it if a slot is left. |
