# exp/2026-11-16

2026-11-16 に書いた実験のスクリプト（36 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-11-16.md にある。

| ファイル | 中身 |
|---|---|
| [agg_v2.py](agg_v2.py) | 11-16 H-AGG (PLAN.md): how a molecule's spectra are combined, from the saved per-spectrum logits (work/fp/<tag>/spec_*.npz of tools/fprank.py). Writes pred_{A,… |
| [bench_speed.py](bench_speed.py) | 11-16 (user: 「LLM_OPTIMIZATION.md などを参考にし、LLMに限らず、GPUの高速化や軽量化などを一通り行ってください。」): where a training step of tools/fprank.py spends its time, and what each speed-up… |
| [bench_speed_base_k31.json](bench_speed_base_k31.json) | JSON data |
| [build_c.py](build_c.py) | 11-16 Trust CV v1, query set C (PLAN.md): structures of the Enveda-180 Zenodo release (record 21346580, CC BY 4.0, D 745148) that are not in train.parquet unde… |
| [build_cv2.sh](build_cv2.sh) | 11-16 H-BASE2 (PLAN.md): the two CV competition directories with half of A blinded (tools/cvtest.py --a_blind), built here one at a time |
| [build_ft_work.py](build_ft_work.py) | 11-16 H-FT (PLAN.md): the work directory for tools/fpft.py = 128 peaks (work_p128) + the public 10,226-bit fingerprint (work_p10k) + the number of collision en… |
| [build_work_p10k.py](build_work_p10k.py) | 11-16 H-FP10K (PLAN.md): the work directory whose fingerprint is the public FPNet's 10,226 bits (tools/fp10k.py), in the layout the tools read (CASMI_WORK): fp… |
| [build_work_p128.py](build_work_p128.py) | 11-16 H-PEAKS (PLAN.md): the work directory with the 128 most intense peaks per spectrum (file names kept: specs64.npz holds [N, 128] arrays, cv/queries_C.npz … |
| [build_work_sim.py](build_work_sim.py) | 11-16 H-SIM (PLAN.md): the work directory with simulated spectra, in the layout tools/fpmodel.py / tools/fprank.py read (CASMI_WORK): structs.parquet the v2 DB… |
| [c_cid.py](c_cid.py) | 11-16: which structures of query set C have a PubChem CID in the Zenodo release (the stand-in of novelty class 2; without = class 3) -> work/cv/structs_C_cid.p… |
| [canon_keys.py](canon_keys.py) | 11-16: the metric's key (tools/metric.ik14: stereo removed -> RDKit 2026.03.3 tautomer canonical -> InChIKey14) for every train SMILES, once. Output /home/yuma… |
| [cv_libsearch.py](cv_libsearch.py) | 11-16: Trust CV v1 (PLAN.md) of the plain library search (tools/libsearch.py) - a check that the CV machinery works and a floor for the class-1 scene; not a su… |
| [dl_base.sh](dl_base.sh) | 11-16: download the input datasets of the public 0.492 lineage (kernel-metadata.json of casmi26-l4-lam035) as zip files, WITHOUT unpacking |
| [dl_base2.sh](dl_base2.sh) | 11-16 13:00: the rest of exp/2026-11-16/dl_base.sh (the PubChem prior resumes from its partial file; fold-safe-fpnet again; the scorer kernel's |
| [dl_files.py](dl_files.py) | 11-16: a Kaggle dataset file by file (the bundle download of dmitriigluzdov/casmi26-fold-safe-fpnet answers 404). Files are saved as they come (never unpacked … |
| [eda.py](eda.py) | 11-16 first look at the CASMI data (columns without the peak arrays). Run: tools/dock.sh run python exp/2026-11-16/eda.py |
| [ens_v2.py](ens_v2.py) | 11-16 H-ENS1 (PLAN.md): the mean of several fingerprint models' molecule predictions (probabilities, or logits) as a new tag's pred_{A,B,C}.npz, then judged by… |
| [fuse_v2.py](fuse_v2.py) | 11-16 (H-CL in PLAN.md: "合わせ = 候補ごとの点を問い合わせの中で z にして足す、重み 1:1"), on the Trust CV v2 DB: a fingerprint model's log-likelihood (work/fp/<fp>/pred_*.npz) and a co… |
| [gen1.py](gen1.py) | 11-16 H-GEN1 (PLAN.md, registered before any result): class-3 candidates by one-step transformations of DB structures (tools/derive.py). Scene S3: the true str… |
| [gen_merge.py](gen_merge.py) | 11-16 H-GEN1b (PLAN.md, registered before any merge result): database candidates and the derivatives of exp/2026-11-16/gen1.py in ONE list, ordered by the fing… |
| [instr.py](instr.py) | 11-16: which non-Enveda spectra look like the test (timsTOF / Q-TOF, positive and negative), to widen the CV queries beyond np-examples. |
| [judge_fp.py](judge_fp.py) | 11-16 judge of H-FP / H-FP2 (PLAN.md, registered before the full runs), Trust CV v1: main = 0.20*MRR(A,S1) + 0.45*MRR(A+C,S2) + 0.35*0; S1 is EXP-001's library… |
| [judge_fp3.py](judge_fp3.py) | 11-16 judge of H-FP3 (PLAN.md, registered before any full-data result): the class-2 ranking "fingerprint log-likelihood + a prior on the precursor mass error",… |
| [judge_fp4.py](judge_fp4.py) | 11-16 judge of H-FP4 (PLAN.md, registered before any full-data result): a candidate window that fits timsTOF's real accuracy. W = the 99% point of ｜ppm - b｜ ov… |
| [mass_err.py](mass_err.py) | 11-16: the precursor mass error of the CV query molecules (median neutral mass over a molecule's spectra, positive mode corrected by -0.000548 Da, as in tools/… |
| [medal_mc.py](medal_mc.py) | 11-16 (user: "メダルを逃す確率も求めてください"): a Monte Carlo of the Private leaderboard from the Public one. |
| [noise_floor.py](noise_floor.py) | 11-16 (past_comp E-14; novozymes `376807`, ICR): how a difference between two rankings would LOOK on the leaderboard's sample sizes. From two per-molecule reci… |
| [past_comp_fetch.sh](past_comp_fetch.sh) | 11-16 (user: 「/mnt/c/Users/xlq/large/kg/ntl/past_comp と同様に、casmi/past_comp 過去の類似コンペをまとめて…」): fetch past Kaggle competitions |
| [prep_cen.py](prep_cen.py) | 11-16 (H-FT): the number of collision energies of every spectrum (the public FPNet's `n_merged` input: 3 for a stepped 20/40/60 spectrum): work/train_cen.npy (… |
| [prep_fp3.py](prep_fp3.py) | 11-16: 4096-bit Morgan fingerprints of radius 3 for every structure (work/structs.parquet order) -> work/fp_morgan3_4096.npy (uint8, packed). |
| [prep_fp_meta.py](prep_fp_meta.py) | 11-16: inputs of the fingerprint models (tools/fpmodel.py), small enough to copy to DL-BoxII. work/fp_morgan2.npy uint8 [S, 256]: packed 2048-bit Morgan finger… |
| [prep_specs.py](prep_specs.py) | 11-16: every train spectrum -> its top-64 peaks (after dropping peaks above precursor + 2 Da and below 0.1% of the base peak), sqrt intensities, L2-normalised;… |
| [pub_to_pred.py](pub_to_pred.py) | 11-16: the public FPNet's logits of cv1's molecules (work/base/pubcmp/<name>.npz from tools/pub_fpnet_pred.py) as pred_{A,C}.npz in the 10k work directory (wor… |
| [pubcmp.py](pubcmp.py) | 11-16 H-PUBCMP (PLAN.md, registered before any number): the PUBLIC FPNet (fold-safe checkpoints; logits from tools/pub_fpnet_pred.py run in the box on cv1's te… |
| [score_base.sh](score_base.sh) | 11-16 H-BASE (PLAN.md): take the public pipeline's outputs out of the box's work directory on DL-BoxII (one file at a time through |
| [struct_table.py](struct_table.py) | 11-16: one row per canonical key: a representative SMILES, the formula, the monoisotopic mass, the number of train spectra and libraries. Output /home/yuma/kg/… |
