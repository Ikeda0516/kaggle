# exp/2026-12-12

2026-12-12 に書いた実験のスクリプト（21 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-12-12.md にある。

| ファイル | 中身 |
|---|---|
| [an_box.py](an_box.py) | 12-12 H-ANALOG (PLAN.md): the analog-conditioned scorers (tools/anrank.py) on the box lists after H-NET4, the registered choice and reading. |
| [build_boxclean.py](build_boxclean.py) | 12-12 H-OWN3 (PLAN.md): work_sim10k_box = work_sim10k_strict without the four box sets' answer structures: every spectrum of them (real or simulated) gets addu… |
| [kops.py](kops.py) | Kaggle steps for the absence (12-11 22:56 plan in PLAN.md). Run inside the casmi container: tools/dock.sh run python kops.py push DIR [MAX_MIN=180] push, retry… |
| [lbcount.py](lbcount.py) | Count the whole leaderboard with the paging API (PLAN.md 12-11 22:56, step 6). tools/dock.sh run python exp/2026-12-12/lbcount.py |
| [look.py](look.py) | 12-12: a look at the CV sets (shape, instrument, adducts, spectra per molecule) and the args of seven fingerprint models (DL-BoxII) |
| [medal_mc2.py](medal_mc2.py) | 12-12 15:2x (user: "最終的なprivate scoreでメダル圏内に入れそうでしょうか。"): a Monte Carlo of the Private leaderboard. |
| [mykernels.py](mykernels.py) | 12-12: my 12 most recently run Kaggle notebooks and their status. |
| [nbcmp.py](nbcmp.py) | Compare a pulled public notebook with a base one, as data (never run it). python3 -I exp/2026-12-12/nbcmp.py BASE_DIR NEW_DIR each holds one .ipynb and kernel-… |
| [neonset.py](neonset.py) | 12-12 H-TUNE follow-up (PLAN.md 12-11 22:56 and 12-12): a chain's box lists with neon17 at another point, replayed from the run's dump (exp/2026-12-11/neondump… |
| [netlib.py](netlib.py) | 12-12 H-NET4 and H-P5IN (PLAN.md): more edges for the network stage (tools/netprop_cell.py), and what P5's slots can give at most. |
| [netlib.sh](netlib.sh) | H-NET4 and H-P5IN (PLAN.md 12-12) |
| [netlib_parity.py](netlib_parity.py) | 12-12 H-NET4: the Kaggle cell (tools/netlib_cell.py) on the box inputs against the lists that were judged (exp/2026-12-12/netlib.py), and on another chain's li… |
| [netlib_parity.sh](netlib_parity.sh) | 12-12 H-NET4: netlib_parity.py on DL-BoxII (the parity of the netlib cell with the box, and the n524neon variant) |
| [ovl.py](ovl.py) | 12-12: how many CV answers are in the train structures, the sim-strict structures and the pool db (DL-BoxII) |
| [own3_box.py](own3_box.py) | 12-12 H-OWN3 (PLAN.md): the own scorers (tools/own3.py) on a chain's box lists, then the registered choice and reading. |
| [own3_s0.sh](own3_s0.sh) | H-OWN3 stage 0 (PLAN.md 12-12): the surviving clean scorers on the box lists of pick 1, then the tune half |
| [p5in.py](p5in.py) | 12-12 H-P5IN stage 2 (PLAN.md): fg_big_e12 (FLARE, train only) re-orders the candidates that are not in neural_ours, inside their own slots. |
| [pubdiff.py](pubdiff.py) | 12-12: neontune vs neon (both with pc+net) on the box and ev250, and a simulation of the Public difference on 125 molecules. |
| [quota.py](quota.py) | 12-12: the Kaggle GPU quota left this week. tools/dock.sh run python exp/2026-12-12/quota.py |
| [rrdump.py](rrdump.py) | 12-12 (user: will we get a medal?): per-molecule reciprocal ranks of our final candidates and of the public clusters' notebooks in the same boxes, for exp/2026… |
| [swapnet.py](swapnet.py) | 12-12 H-NET4: a finished package with its netprop cell replaced by the netlib cell (tools/mknb.py), nothing else changed. python exp/2026-12-12/swapnet.py SRC_… |
