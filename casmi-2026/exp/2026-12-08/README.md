# exp/2026-12-08

2026-12-08 に書いた実験のスクリプト（18 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-12-08.md にある。

| ファイル | 中身 |
|---|---|
| [avshift.py](avshift.py) | 12-08 H-AV (PLAN.md; user 12-08 18:27 prompt: train/test distribution, adversarial validation): how unlike the hidden test are the four clean CV sets, and whic… |
| [box_ev.py](box_ev.py) | 12-08 H-EV250: exp/2026-12-04/box_nb.py on the class-1 set ev250 (exp/2026-12-08/build_ev250.py), without touching casmi.allnb. |
| [box_mf.py](box_mf.py) | 12-08 H-MULTIFAM (PLAN.md, EXP-168): run the notebook's re-rank cell (tools/mfnb.py) in the box on n523snap's files of a CV set. |
| [build_ev250.py](build_ev250.py) | 12-08 H-EV250 (PLAN.md; user 12-08 18:27 prompt 「学習データとテストデータの分割をまねる」): a CV set like the hidden test's class 1. |
| [cvlb.py](cvlb.py) | 12-08 H-CVLB (PLAN.md; user 12-08 18:27 prompt: 「Trust CVの値が信用できるものか…確かめてください」): does Trust CV agree with the Public LB? |
| [evdup.py](evdup.py) | 12-08 H-EV250 (PLAN.md): how easy is ev250's class 1? The best cosine of each query against the library copy's spectra of the same structure (other libraries),… |
| [evscore.py](evscore.py) | 12-08 H-EV250 (PLAN.md): score chains on the class-1 Enveda set ev250 and set the order beside Public. |
| [extlib_census.py](extlib_census.py) | 12-08 H-EXTLIB (PLAN.md): what the declared extra spectral libraries add beyond what the chains already search. |
| [extlib_d.py](extlib_d.py) | 12-08 H-EXTLIB (PLAN.md): build "Source D", the declared extra libraries' spectra of structures the chain cannot already find. |
| [extlib_sim.py](extlib_sim.py) | 12-08 H-EXTLIB (PLAN.md): what Source D would do to the chain's final lists on sets whose answers it never holds. |
| [mfcmp.py](mfcmp.py) | 12-08 H-MULTIFAM box check (PLAN.md): the notebook cell's lists in the box (own/n523mf@SET, exp/2026-12-08/box_mf.py) against the CV run's lists (multifam.py -… |
| [mfloso.py](mfloso.py) | 12-08 H-MFLOSO (PLAN.md): pool the four leave-one-set-out runs of exp/2026-12-08/multifam.py (--loso=SET --p5 --save-lists). |
| [mfpop.py](mfpop.py) | 12-08 H-MULTIFAM diagnostics (PLAN.md): is the ensemble's gain the kind that fell on Public before (EXP-092..095: the stacking lifted well-documented answers, … |
| [mfrun.py](mfrun.py) | 12-08 H-MULTIFAM (PLAN.md, EXP-168): re-rank n523's final lists in the notebook by the 10-family ensemble, the way exp/2026-12-08/multifam.py measured it on th… |
| [multifam.py](multifam.py) | 12-08 H-MULTIFAM (PLAN.md; user 12-08 15:25: 「多様なモデルでのアンサンブルを行いましたでしょうか。例えば、GBDT・ニューラルネット・ 線形モデル・k近傍法・ERT・ランダムフォレスト・RGF・FFM・そのほか、論文や公開codeやdiscussionに登場するものなど」… |
| [nostrat_nb.py](nostrat_nb.py) | H-NOSTRAT (PLAN.md 12-08): a public notebook with its STRAT cell off. |
| [snapdiff.py](snapdiff.py) | 12-08 H-MULTIFAM2 prep: which stage snapshots of another chain's box run are the same lists as n523snap's (the shared cells). |
| [swapcount.py](swapcount.py) | H-SAMEENV5 (PLAN.md 12-08): what one cell did to the lists of a set (read only). |
