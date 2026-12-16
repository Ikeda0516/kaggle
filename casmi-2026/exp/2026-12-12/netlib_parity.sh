#!/bin/bash
# 12-12 H-NET4: netlib_parity.py on DL-BoxII (the parity of the netlib cell with the box, and the n524neon variant)
# 12-16: copied from DL-BoxII, where it was the only copy (the old folder names: RENAMES.tsv).
cd ~/casmi || exit 1
export CUDA_VISIBLE_DEVICES=2 PY=$HOME/ntl/.venv/bin/python OMP_NUM_THREADS=8
export PYTHONPATH=src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09:exp/2026-12-11:$HOME/casmi/pylib
O=$HOME/kg/casmi/work/netlib1212; E=$HOME/kg/casmi/work/endgame
$PY exp/2026-12-12/netlib_parity.py $O $E/netlib_parity.json
$PY exp/2026-12-12/netlib_parity.py $O $E/netlib_n524neon.json TAG=n524neon
