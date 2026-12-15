# exp/2026-12-09

2026-12-09 に書いた実験のスクリプト（12 個）。説明は各ファイルの先頭の docstring かコメントの 1 行目（tools/tidy_publish.py readmes が作った）。結果と判断は EXP_SUMMARY.md と docs/plan/2026-12-09.md にある。

| ファイル | 中身 |
|---|---|
| [e180x.py](e180x.py) | H-E180X: how often the chain ranks a synthetic enveda-180 structure above the answer. |
| [ionprof.py](ionprof.py) | 12-09 H-IONPROF (PLAN.md): which polarities and adducts a molecule shows, as evidence independent of the MS/MS scorers. |
| [isdb_cv.py](isdb_cv.py) | 12-09 H-ISDB (PLAN.md): re-rank the chain's final 25 with ISDB-LOTUS in-silico spectra (CFM-ID 4), CV on the four clean sets. |
| [isdb_replay.py](isdb_replay.py) | 12-09 H-ISDB (PLAN.md): replay the notebook cell (tools/isdb_post.run) on the box's lists of the four clean sets. |
| [isobound.py](isobound.py) | 12-09 H-ISOBOUND (PLAN.md): why does no added scorer fix the chain's isomer mistakes? |
| [mrrloss.py](mrrloss.py) | 12-09 H-BOTTLENECK (PLAN.md): where does the chain lose MRR on the four clean sets? |
| [mrrtype.py](mrrtype.py) | 12-09 H-BOTTLENECK part 2 (PLAN.md): what kind of mistake costs the chain its MRR on the four clean sets. |
| [no7_judge.py](no7_judge.py) | 12-09 H-NO7 (PLAN.md): the chain with Stage 7 inert (s531no7) against s531snap, by the registered rule as amended at 21:58. |
| [pc_cv.py](pc_cv.py) | 12-09 H-PCLOUD (PLAN.md): re-rank the chain's final 25 with the point-cloud forward model (tools/pcfwd.py); CV on the four clean sets with the ISDB rule (exp/2… |
| [pc_stage.sh](pc_stage.sh) | 12-09 H-PCLOUD / H-PCISO (PLAN.md): stage the private dataset ikeda0516/casmi-pcfwd from a registered CV's choice and upload it. |
| [s7sim.py](s7sim.py) | H-S7SIM: what the chain's Stage 7 would do on real timsTOF natural-product spectra. |
| [stagewise.py](stagewise.py) | 12-09 EXP-195: how each stage of a chain changes the answers' ranks (the snapshots snap_c*.csv of exp/2026-12-05/snapnb.py). |
