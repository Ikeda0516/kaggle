#!/bin/bash
# H-RANKLAB-LOCAL (PLAN.md 11-29 20:12): two RankLab workers on the local GPU for HOURS, as an island of their own (run numbers from 500000).
# The pack is work/lab2 (same sha256 as DL-BoxII's), the runs are work/ranklab_local, the report is oof/ranklab_local/. Nothing is written
# to DL-BoxII. Stop: touch /home/yuma/kg/casmi/work/ranklab_local/STOP (the workers stop before the next experiment).
# usage: bash exp/2026-11-29/ranklab_local.sh HOURS
set -u; H=${1:-4}; K=/home/yuma/kg/casmi/work; cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1; PY=${PY:-python3}
[ -f "$K/lab2/base.json" ] && [ -f "$K/ranklab_local/runs/t499999_r0/failed.json" ] || { echo "the pack or the placeholder is missing"; exit 2; }
mkdir -p oof/ranklab_local "$K/ranklab_local/log"; P=()
for k in 1 2; do "$PY" -m casmi.lab.worker "$K/lab2" "$K/ranklab_local" "$H" --oof oof/ranklab_local >> "$K/ranklab_local/log/w$k.log" 2>&1 & P+=($!); sleep 20; done
rc=0; for p in "${P[@]}"; do wait "$p" || rc=$?; done; exit $rc
