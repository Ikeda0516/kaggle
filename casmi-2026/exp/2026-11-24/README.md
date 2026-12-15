# exp/2026-11-24

2026-11-24 に書いた実験のスクリプト（27 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-24.md にある。

| ファイル | 中身 |
|---|---|
| [extlib2_filter.py](extlib2_filter.py) | 11-24 H-506 (PLAN.md): a copy of nakhun/casmi26-extlib2 without the cv2a+cv2b answer structures (extlib2 holds ~95% of the A keys; the other libraries ~30%). F… |
| [lane_506.sh](lane_506.sh) | 11-24 H-506 (PLAN.md): the 0.506 public notebook (pablodiegoo/enveda-casmi26-starter-notebook v29, exp/2026-11-24/r506.ipynb) unchanged in the |
| [lane_multi.sh](lane_multi.sh) | 11-24 H-MULTIARM (PLAN.md): the 0.505 notebook with many post-processing arms in one run (tools/multiarm.py), on one CV set in the box, |
| [lane_var.sh](lane_var.sh) | 11-24 H-SW505 (PLAN.md): one switch variant of the 0.505 public notebook (exp/2026-11-23/r505.ipynb, tools/nbvar.py) on one CV set in the box, |
| [lbstat.py](lbstat.py) | 11-24: the latest leaderboard CSV: medal lines (gold, silver, bronze), the top 15, the most common scores, the rank a given score would get. |
| [local_lanes.sh](local_lanes.sh) | 11-24: run public-notebook lanes on THIS machine's A5000 (tools/lbox.sh via BASE_RUNNER) from the queue jobq/local_lanes.tsv |
| [ma505.tsv](ma505.tsv) | data table (37 lines) |
| [ma505_g1.tsv](ma505_g1.tsv) | data table (10 lines) |
| [ma505_g2.tsv](ma505_g2.tsv) | data table (10 lines) |
| [ma505_g3.tsv](ma505_g3.tsv) | data table (19 lines) |
| [mirror_base.sh](mirror_base.sh) | 11-24 user 「常に4つのGPUが有効活用できるように」: mirror the public-chain inputs of DL-BoxII's /var/tmp/casmi_base (the ones lane_505.sh / |
| [msgpt_eval.py](msgpt_eval.py) | 11-24 H-MSGPT (PLAN.md) judge: MS-GPT standalone hit@1/@10 and the registered combination (chain 0.492's ranks 21-25 replaced by MS-GPT's top-5 not already in … |
| [msgpt_inputs.py](msgpt_inputs.py) | 11-24 H-MSGPT (PLAN.md): MS-GPT inputs (the NPLIB1 benchmark layout) for np2b2 and the C3 molecules of cv2a+cv2b. Per molecule: the supported positive-ion spec… |
| [msgpt_leak.py](msgpt_leak.py) | 11-24 E-22: overlap of MS-GPT's training structures (NPLIB1 train/val; MIST/MS-GPT were trained on NPLIB1 or MassSpecGym) with our answers. |
| [msgpt_run.sh](msgpt_run.sh) | 11-24 H-MSGPT: inside tools/gbox.sh (cwd /out/work): MIST cache -> MS-GPT query -> rank, for each input set /out/inp/<name>/test |
| [np2b2_fill.py](np2b2_fill.py) | 11-24 H-NP2FIX (PLAN.md): np2b2's 3 molecules whose MassBank records have no precursor m/z (13 rows) make every 0.495-lineage notebook stop ("Engine 2 did not … |
| [offload_mdx.sh](offload_mdx.sh) | 11-24 user: move finished intermediate dirs from DL-BoxII (/home 97% full) to the lab server's /large/GROUP/aaa/mm/archive. |
| [popx_eval.py](popx_eval.py) | 11-25 H-POPX (PLAN.md, E-05): chain 0.492's 25 re-ordered by z(-rank) + lam z(log1p(n_pmid) + log1p(n_patent)) (PubChem Extras, lab server), lam crossed betwee… |
| [popx_keys.py](popx_keys.py) | 11-25 H-POPX: standard InChIKey-14 of every candidate of the chain's submissions (0.492 cv2a/cv2b/np2b2, 0.505 cv2a/cv2b) and of the answers. |
| [pubchem_extras_mdx.sh](pubchem_extras_mdx.sh) | 11-24 user: large downloads to the lab server. PubChem Extras (CID -> InChIKey / PMID / Patent / SMILES / synonyms, ~17 GB) for |
| [pubchem_pop.py](pubchem_pop.py) | 11-25 H-POPX (PLAN.md), run on the lab server: PubChem Extras -> one row per InChIKey-14 (first block of the standard InChIKey): n_pmid / n_patent / n_syn (sum… |
| r506.ipynb（公開版では省いた: 公開ノートの写し） | Enveda CASMI 2026 (`v30`): Dual-Neural Ensemble (`v1 + v80`), `Omni-Adduct N-1c`, `D-L1`, `ExtLib GNPS-Full`, `P5 Tail -> FR 3-25`, `APRIOR`, `UNIQ 1.1`, `NPX`… |
| [sjtu_get.py](sjtu_get.py) | SJTU pan anonymous share: list (tree) or download files. usage: sjtu.py list ｜ sjtu.py get OUTDIR PREFIX... |
| [stack505.py](stack505.py) | 11-24 H-STACK (PLAN.md): features of the 0.505 chain's final 25 candidates per molecule from its own evidence, then tools/stack.py. usage: stack505.py [--flare… |
| [sub_v4.py](sub_v4.py) | 11-24 (user request): submit the newest version of the public notebook heliosli/public-inference-pipeline-v4-final (Public 0.508) as is, via tools/autosub.py. |
| [subform_check.py](subform_check.py) | 11-24 H-MSGPT: agreement of tools/subform.py with NPLIB1's own peak formulas (test split), on the peaks they annotated. |
| [sw505.tsv](sw505.tsv) | data table (11 lines) |
