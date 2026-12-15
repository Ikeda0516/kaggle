# exp/2026-12-15

2026-12-15 に書いた実験のスクリプト（5 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-12-15.md にある。

| ファイル | 中身 |
|---|---|
| [final_result.py](final_result.py) | 12-15 (after the deadline, 08:59 JST): our Private scores and the final leaderboard. Report only, nothing is submitted. |
| [rank_now.py](rank_now.py) | 12-15 after the deadline: our Private rank right now (first 1,000 rows only, one call), while late submissions are still being scored. tools/dock.sh run python… |
| [stop_after_deadline.sh](stop_after_deadline.sh) | 12-14 23:2x: put logs/pub_runs/STOP in this repository at 12-15 09:00:30 JST (the deadline is 08:59), so that no /pub window runs after it. |
| [w3_block.py](w3_block.py) | 12-14 23:4x: the public 0.535 notebook (cosmorin, W3 rule, published 12-14 ~20:13 JST): what N copies do to the medal odds of the selected pair. Report only. t… |
| [watch.sh](watch.sh) | 12-15: the hourly check before the deadline (list only, nothing is submitted): the two selected, the best public notebooks, cosmorin-type new titles by date, o… |
