#!/bin/bash
# H-NET4 and H-P5IN (PLAN.md 12-12)
# 12-16: copied from DL-BoxII, where it was the only copy (the old folder names: RENAMES.tsv).
cd ~/casmi || exit 1
export CUDA_VISIBLE_DEVICES=2 PY=$HOME/ntl/.venv/bin/python OMP_NUM_THREADS=8
export PYTHONPATH=src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11:$HOME/casmi/pylib
O=$HOME/kg/casmi/work/netlib1212; E=$HOME/kg/casmi/work/endgame
nice -n 5 $PY exp/2026-12-12/netlib.py p5 $E/p5in_1212.json || echo P5_FAILED
nice -n 5 $PY exp/2026-12-12/netlib.py edges $O np2b2f np3 nk2f nkf ev250x ev250xx || exit $?
nice -n 5 $PY exp/2026-12-12/netlib.py tune $O $E/net4_tune.json
