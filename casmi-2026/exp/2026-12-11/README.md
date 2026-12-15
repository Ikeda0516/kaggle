# exp/2026-12-11

2026-12-11 に書いた実験のスクリプト（13 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-12-11.md にある。

| ファイル | 中身 |
|---|---|
| [box_u.py](box_u.py) | 12-11 H-NO7U (PLAN.md): exp/2026-12-04/box_nb.py on a set whose libraries are NOT swapped for filtered copies. |
| [eda_family.py](eda_family.py) | EDA (12-11): do the questions of one set form families (close structures with close spectra)? |
| [ionprior.py](ionprior.py) | H-ION (PLAN.md 12-11): which ion modes / adducts a molecule shows is evidence about its structure. |
| [neglib.py](neglib.py) | 12-11 H-NEGLIB (PLAN.md): negative library evidence. A class-2 or class-3 answer has no public spectrum by definition (the box sets removed the answers' spectr… |
| [neona.py](neona.py) | 12-11 H-NEONA (PLAN.md): put ONE cell of a public notebook into our notebook, right after the cell that precedes it in the public notebook (matched by its exac… |
| [neondump.py](neondump.py) | 12-11 H-TUNE (PLAN.md): add a side-effect-only dump of neon17's fusion inputs to a notebook that carries the neon17 cell. |
| [neontune.py](neontune.py) | 12-11 H-TUNE (PLAN.md): replay neon17's ranks 2-25 order from its dump (exp/2026-12-11/neondump.py) for a grid of (alpha_jn, w_log, rrf_alpha), choose on the t… |
| [netprop.py](netprop.py) | H-NET (PLAN.md 12-11 14:18): rerank each question's candidates through the test's own spectral network. |
| [netprop_chain.py](netprop_chain.py) | H-NET3C (PLAN.md 12-11 14:45): the Kaggle cell (tools/netprop_cell.py) on one chain's box lists, fixed rule, no tuning. |
| [netprop_parity.py](netprop_parity.py) | Parity (12-11): the Kaggle cell (netprop_cell.run) on the box inputs gives the lists H-NET3 was judged on. |
| [pc_u.py](pc_u.py) | 12-11 H-PCU (PLAN.md): the point-cloud rerank as adopted (pciso_ctl, w 2) read on an unfiltered set (np3u: class 1 found through libraries that train does not … |
| [pcnet.py](pcnet.py) | 12-11 H-PCNET (PLAN.md): the Kaggle point-cloud cell (tools/pc_post.run, the shipped model.pt / pc_choice.json) applied to one chain's box lists, as a new box … |
| [u_judge.py](u_judge.py) | 12-11 H-NO7U (PLAN.md): compare two box runs on an unfiltered set (exp/2026-12-11/box_u.py), np3 MULTIPLEX out. |
