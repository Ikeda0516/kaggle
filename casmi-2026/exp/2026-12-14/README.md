# exp/2026-12-14

2026-12-14 に書いた実験のスクリプト（19 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-12-14.md にある。

| ファイル | 中身 |
|---|---|
| [dups.py](dups.py) | 12-13 Task 2: candidates of one list with the same METRIC key (a later copy can never score and pushes the rest down one rank). $PY exp/2026-12-14/dups.py TAG … |
| [emax2.py](emax2.py) | 12-13 Task 4 (docs/final_pick.md): the pairs of the decision table on the same draws of 275 Private molecules. Report only. |
| [extd_control.py](extd_control.py) | 12-13 Task 2: a positive control of the Source D cell (tools/extd.py): spectra of Source D itself, disturbed, as the hidden test. tools/dock.sh run python exp/… |
| [fmtbox.py](fmtbox.py) | 12-13 Task 4: the form of every box list in K/work/endgame/full (fmtcheck.check), the metric's keys made once in parallel. |
| [fmtcheck.py](fmtcheck.py) | 12-13 Task 4: the form of a submission.csv (rows, columns, 25 per list, empties, unreadable SMILES, repeats by SMILES and by the metric's key). |
| [fullcmp.py](fullcmp.py) | 12-13 Task 1 (PLAN.md H-NOSTRATFULL): the finals as a whole in the box: each chain's list after its own stages and the Kaggle netlib cell, side by side: MRR pe… |
| [guard.py](guard.py) | 12-13 Task 4: a session-time guard for the two own cells that have none (pcfwd 8.5 h, extd 8.85 h). Past it the cell raises inside its own try, so submission.c… |
| [medal3.py](medal3.py) | 12-14 Task 4 (docs/final_pick.md): the medal simulation (exp/2026-12-12/medal_mc2.py, weights corrected on 12-14) for the pairs of the decision table. |
| [medal_pairs.py](medal_pairs.py) | 12-14 22:5x (user: "どうしてもメダルが欲しいです。"): the medal simulation for EVERY pair of the submitted versions, to see whether another pair is better for the medal itsel… |
| [n524_pc.py](n524_pc.py) | 12-13 H-N524PC (PLAN.md): the n524 final with the point-cloud cell, put where the s531 final has it (right before the netlib cell). python3 exp/2026-12-14/n524… |
| [newkernels.py](newkernels.py) | 12-14: public notebooks of the competition run since 12-11 (three sort orders, two pages), with title and votes. |
| [nostrat_full.py](nostrat_full.py) | 12-13 H-NOSTRATFULL (PLAN.md): the s531 lineage without STRAT and without the neural rank-1 swap, everything else byte for byte. |
| [pubex_audit.py](pubex_audit.py) | 12-13 Task 2 (PLAN.md): do the pubex cell's keys miss any copy of the 250 published examples? Report only. |
| [pubex_leak.py](pubex_leak.py) | 12-13 Task 2: on the box lists, how many candidates are a published example for the metric (canonical tautomer key) but pass the pubex cell (raw key)? Report o… |
| [selected.py](selected.py) | 12-14: does the Kaggle API show which submissions are selected for the final score? (read only) |
| [short.py](short.py) | 12-14 Task 4: which box lists are shorter than 25 (read only). |
| [subnames.py](subnames.py) | 12-14: what the Submissions page shows for our last submissions (title, file name, description, version URL). |
| [swap_extd.py](swap_extd.py) | 12-13 Task 2: put today's extd cell (two adducts added) in place of the old one in a built package, nothing else. python3 exp/2026-12-14/swap_extd.py DIR refus… |
| [wcheck.py](wcheck.py) | 12-14: the molecule weights of medal_mc2.load (the simulations) against allnb_hold.weights (the box MRR): per group the share, the number of molecules and the … |
