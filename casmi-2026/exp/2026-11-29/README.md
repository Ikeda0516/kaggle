# exp/2026-11-29

2026-11-29 に書いた実験のスクリプト（18 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-29.md にある。

| ファイル | 中身 |
|---|---|
| [allnb_keys.py](allnb_keys.py) | Fill the key cache with the chain lists and the answers (H-ALLNB). |
| [allnb_plan.py](allnb_plan.py) | Write the screening's plan: one directory per notebook (text only). |
| [census_cand.py](census_cand.py) | Candidates for the screening: every family that makes a submission. |
| [census_fam.py](census_fam.py) | List the families that differ from the base chain. |
| [census_fetch.py](census_fetch.py) | Download the data sets of the screening (zip files, never opened here). |
| [census_list.py](census_list.py) | List EVERY public notebook of the competition (not only the top ones). |
| [census_pull.py](census_pull.py) | Pull the text of every public notebook in the census (never executed). |
| [census_push.sh](census_push.sh) | H-ALLNB: send every finished download to DL-BoxII and unpack it inside the box (tools/dbox.sh unzip). Runs until the download container is gone. |
| [census_scan.py](census_scan.py) | Read every public notebook as text and group them (nothing is run). |
| [census_sel.py](census_sel.py) | 11-29: from the census of public notebooks (cand.parquet), the submittable non-base families and the datasets still to fetch for them. usage: census_sel.py DIR |
| [census_sizes.py](census_sizes.py) | Total size of every dataset the representatives need (listing only). |
| [census_sizes2.py](census_sizes2.py) | Sizes of the needed datasets by owner (few calls, slow on purpose). |
| [census_view.py](census_view.py) | Summarise the census (families, data sources, distance to the base). |
| [census_view2.py](census_view2.py) | 11-29: from the census of public notebooks, the rarely used datasets and the most used kernel and model sources. usage: census_view2.py DIR |
| [gen_hits.py](gen_hits.py) | H-GENHIT: how often does the P5 generator make an unseen answer? |
| [ranklab_local.sh](ranklab_local.sh) | H-RANKLAB-LOCAL (PLAN.md 11-29 20:12): two RankLab workers on the local GPU for HOURS, as an island of their own (run numbers from 500000). |
| [set_pipeline.sh](set_pipeline.sh) | 11-29 H-TRIP (PLAN.md): one job = one new b1n-type CV set end to end, unattended (the 11/30-12/3 trip): |
| [vtkeep_eval.py](vtkeep_eval.py) | 11-29 H-VTKEEP (PLAN.md): kmax1 (the 0.510/0.511 public family) with only the P5 inserts dropped (virtual-NP inserts kept), on every CV set with the 0.509-fami… |
