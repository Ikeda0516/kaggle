#!/bin/bash
# 11-28: the scoring tail of exp/2026-11-24/lane_multi.sh (and lane_multi509.sh) for a multi-arm run whose lane stopped at the answers-file
# bug (A unset): copies each arm's submission to work/chain/ma and scores it. usage: rescore_arms.sh SET TAG   (run from the repo root)
set -u; S=$1; TAG=$2; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
B=${DBOX_BASE:-/var/tmp/casmi_base}; W=$B/run/ma_${TAG}_$S/work; A=$S; [ "$S" = np2b2f ] && A=np2b2
C=$HOME/kg/casmi/work/chain; mkdir -p oof "$C/ma"; ls "$W"/arms/sub_*.csv >/dev/null 2>&1 || { echo "no arms in $W"; exit 3; }
cp "$W"/arms/arms_report.json "oof/ma_${S}_${TAG}_report.json"
for f in "$W"/arms/sub_*.csv; do a=$(basename "$f" .csv); a=${a#sub_}; cp "$f" "$C/ma/sub_${TAG}_${a}_$S.csv"
  $PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$f', pd.read_parquet('$C/ans_$A.parquet')); d.to_parquet('oof/base_${S}_${TAG}_${a}.parquet', index=False); print('SCORED $S $TAG $a', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
done
