# exp/2026-11-26

2026-11-26 に書いた実験のスクリプト（6 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-26.md にある。

| ファイル | 中身 |
|---|---|
| [lane_adp.sh](lane_adp.sh) | 11-26 H-ADDUCTPRIOR (PLAN.md): train the adduct-set MLP on the train timsTOF (CV answers removed), then rerank the 0.505 chain's 25 |
| [lane_dn.sh](lane_dn.sh) | 11-26 H-DREAMSNET (PLAN.md): local A5000. DreaMS embeddings (box) of the 4 CV query sets and the full train, library pooled with |
| [lane_push.sh](lane_push.sh) | 11-26 H-STACK-DIAG (PLAN.md): the H-STACK kernel scored Public 0.416 (0.505 expected). Run the EXACT pushed notebook |
| [ma505_r3.tsv](ma505_r3.tsv) | data table (10 lines) |
| [ma505_r4.tsv](ma505_r4.tsv) | data table (10 lines) |
| [wait_submit_ma2.sh](wait_submit_ma2.sh) | 11-26 H-MULTIARM-2 Public check (PLAN.md 13:20): wait for casmi-own-ma2 v1 to finish on Kaggle, count today's (UTC) submissions, submit it. |
