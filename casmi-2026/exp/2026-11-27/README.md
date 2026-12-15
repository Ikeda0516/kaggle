# exp/2026-11-27

2026-11-27 に書いた実験のスクリプト（17 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-27.md にある。

| ファイル | 中身 |
|---|---|
| [agentpack.py](agentpack.py) | 11-27 H-AUTOLAB (PLAN.md): the read-only data pack that agent-written experiment code reads inside the keyless GPU box on DL-BoxII ($B/in/agentpack, mounted at… |
| [build_nk.py](build_nk.py) | 11-27 Trust CV v3 (3) H-NK (PLAN.md): a chain-CV set whose answers are NOT in any natural-product table (every NP answer of cv2/np2b/np3 is in the casmi-np-key… |
| [cmprun.py](cmprun.py) | 11-27 Trust CV v3: paired per-molecule difference of two scored chain runs (oof/base_<set>_<run>.parquet, tools/cvtest.score output). usage: cmprun.py NEW OLD … |
| [cv2lib.py](cv2lib.py) | 11-27 Trust CV v3 (2c, PLAN.md): copies of the 0.505/0.509 chains' spectral libraries without the hidden answers of one cv2 set (A2 + C3), so that A2 is class … |
| [fetch509.sh](fetch509.sh) | 11-27 H-STACK-509-PREP: copy a finished r509 run's evidence (exp/2026-11-25/lane_509.sh keeps it) from DL-BoxII to work/chain/ev, then score |
| [fetch_ev.sh](fetch_ev.sh) | 11-27 Trust CV v3: copy a finished chain run's evidence from DL-BoxII (lanes keep neural_ours/neural_public.parquet, variants/ and |
| [kitlf_assemble.sh](kitlf_assemble.sh) | 11-27 Trust CV v3 (PLAN.md): build the two substitute inputs of one CV set T (cv2a ｜ cv2b) from the scorers retrained on that set's own train |
| [kitlf_assemble509.sh](kitlf_assemble509.sh) | 11-27 H-509LF (PLAN.md): build the two extra substitute inputs that the 0.509 notebook needs for one CV set T (cv2a ｜ cv2b), besides the |
| [lane_505lf.sh](lane_505lf.sh) | 11-27 Trust CV v3 (PLAN.md): the 0.505 notebook (exp/2026-11-23/r505.ipynb, md5 f6993570) unchanged in the box on one CV set, but with the chain's |
| [lane_509lf.sh](lane_509lf.sh) | 11-27 H-509LF (PLAN.md): the 0.509 notebook (exp/2026-11-25/r509.ipynb, md5 7d51eb90) unchanged in the box on cv2a / cv2b, with all four of |
| [lane_lf3.sh](lane_lf3.sh) | 11-27 Trust CV v3 (2c, PLAN.md): a public chain notebook unchanged in the box on cv2a / cv2b with BOTH known leaks of the CV removed: |
| [move_mdx.sh](move_mdx.sh) | 11-27 user: 「C: の空きを大幅に確保するために、casmiようのコンペのssh接続先のディレクトリ /large/GROUP/aaa/mm にファイルを移動してもいいです。」 |
| [stack509.py](stack509.py) | 11-27 H-STACK-509-PREP (PLAN.md): the H-STACK-NOVEL cell (tools/mknb.py --post stacknovel, weights stack505_w.json unchanged) run on a finished chain's own fil… |
| [stack_sim.py](stack_sim.py) | 11-27 H-STACK 仮説 (d) (PLAN.md): the saved H-STACK weights (the pushed stack505_w.json) applied to the chain 0.505's CV evidence with simulated rerun failures: … |
| [v3check.py](v3check.py) | 11-27 Trust CV v3, the condition to trust it (PLAN.md, registered 20:27): on one finished chain run of a CV set, apply the four post- processing cells whose Pu… |
| [vt_match.py](vt_match.py) | 11-27 H-VT400 (PLAN.md): label the visible test.parquet (400 molecules, 1,213 timsTOF spectra, the hidden test's format) by finding each spectrum in train.parq… |
| [vt_peek.py](vt_peek.py) | 11-27: a look at the visible test.parquet (columns, adducts, instruments, spectra per molecule) and the column names of train.parquet. |
