# exp/2026-11-21

2026-11-21 に書いた実験のスクリプト（7 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-21.md にある。

| ファイル | 中身 |
|---|---|
| [cmp_subs.py](cmp_subs.py) | 11-21: paired comparison of two submissions per CV set (per-molecule RR difference, molecule bootstrap SE, per answer group). usage: cmp_subs.py DIR (DIR holds… |
| [known_pairs.py](known_pairs.py) | 11-21 E-05 groundwork: isomer pairs (chain rank 1/2, same formula, answer among them) by whether each candidate has train spectra. |
| [known_sw.py](known_sw.py) | 11-21 H-KNOWNSW (E-05): within a chain rank-1/2 same-formula pair with exactly one train-known structure K, put K first iff the best cosine between the query s… |
| [lane_trainret.sh](lane_trainret.sh) | 11-21 H-TRAINRET (PLAN.md): the public trainret notebook unchanged in the box on CV sets. usage: lane_trainret.sh GPU SET [SET...] |
| [np_first.py](np_first.py) | 11-21 H-NPFIRST (past_comp E-06): swap chain rank 1 and 2 when same formula, rank 1 not in a natural-product DB and rank 2 is. Paired per-molecule RR differenc… |
| trainret.ipynb（公開版では省いた: 公開ノートの写し） | CASMI26 LB 0.510 (attempt) ｜ Peaks to Structures + Network (LAM 0.35) + train-spectrum retrieval |
| [trainret2.py](trainret2.py) | 11-21 H-TRAINRET2: the train-spectrum retrieval overlay that gloriachen0816/casmi26-0510-trainret INTENDED (its def _insert is swallowed by a comment, so on Ka… |
