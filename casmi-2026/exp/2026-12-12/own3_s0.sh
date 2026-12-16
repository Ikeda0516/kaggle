#!/bin/bash
# H-OWN3 stage 0 (PLAN.md 12-12): the surviving clean scorers on the box lists of pick 1, then the tune half
# 12-16: copied from DL-BoxII, where it was the only copy (the old folder names: RENAMES.tsv).
cd ~/casmi || exit 1
export CUDA_VISIBLE_DEVICES=1 PY=$HOME/ntl/.venv/bin/python OMP_NUM_THREADS=4
export PYTHONPATH=src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11:$HOME/casmi/pylib
W=$HOME/kg/casmi/work_p10k/fp; O=$HOME/kg/casmi/work/own3; E=$HOME/kg/casmi/work/endgame
nice -n 5 $PY exp/2026-12-12/own3_box.py score $O TAG=s531neontunepc frbig2=$W/frbig2_e12 frpcm=$W/frpcm_e8 flbig=$W/fl_big_pcm_e12 gft=$W/gft_d384_ft2 || exit $?
date; echo FOUR_DONE
nice -n 5 $PY exp/2026-12-12/own3_box.py score $O TAG=s531neontunepc pcd=$W/pc_d384_e8r || exit $?
date; nice -n 5 $PY exp/2026-12-12/own3_box.py tune $O $E/own3_s0_tune.json TAG=s531neontunepc s0=frbig2+frpcm+flbig+gft+pcd
