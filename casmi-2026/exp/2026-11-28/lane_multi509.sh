#!/bin/bash
# 11-28 (PLAN.md H-510CV, copy of exp/2026-11-24/lane_multi.sh for the 0.509 notebook exp/2026-11-25/r509.ipynb and its datasets): the 0.509 notebook with many post-processing arms in one run (tools/multiarm.py), on one CV set in the box,
# mounts as exp/2026-11-23/lane_505.sh; each arm's submission is scored (tools/cvtest.py) -> oof/base_<set>_<tag>_<arm>.parquet.
# usage (a worker job): bash exp/2026-11-24/lane_multi.sh SET ARMS_TSV TAG
set -u; S=$1; F=$2; TAG=$3; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
B=${DBOX_BASE:-/var/tmp/casmi_base}; R=ma_${TAG}_$S; W=$B/run/$R/work
mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; rm -rf "$B/run/$R/tmp/multiarm"
$PY tools/multiarm.py build exp/2026-11-25/r509.ipynb "$W/nb.ipynb" --arms "$F" || exit 2
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
case $S in np2b2*) MB=${MB}_np2b; GN=${GN}_np2b2;; np3) MB=${MB}_np3; GN=${GN}_np3;; nk|nkf) MB=${MB}_nk; GN=${GN}_nk;; nk2*) MB=${MB}_nk2; GN=${GN}_nk2;; b1n*) T=${S%f}; MB=${MB}_$T; GN=${GN}_$T;; esac   # 11-29: b1n, b1n2(f), b1n3 ... (an f set uses its parent set's libraries)   # 11-28: the sets of lane_505n.sh
A=$S; [ "$S" = np2b2f ] && A=np2b2   # the answers file (11-28 fix: this had slipped into the comment above)
EX="$MB sanpier__casmi-spectrum-model-v1 $GN dmitriigluzdov__casmi26-fold-safe-fpnet taeyangg4__casmi26-fr3to25-clean dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark dmitriigluzdov__casmi26-pubchem-popularity-prior dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets bgunshui__casmi26-scorer-v2-model ishankarnick__casmi-scorer-x1full ishankarnick__casmi26-vt0 ishankarnick__casmi26-vtlp sanpier__catalogue-experiment-saner metric__rdkit-2026-3-3-wheel"
echo "$(date '+%m-%d %H:%M:%S') start $R gpu ${CUDA_VISIBLE_DEVICES-}"
BASE_ONLY=1 BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp; rc=$?
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$rc"
C=$HOME/kg/casmi/work/chain; mkdir -p oof "$C/ma"; ls "$W"/arms/sub_*.csv >/dev/null 2>&1 || { echo "no arms"; exit 3; }
cp "$W"/arms/arms_report.json "oof/ma_${S}_${TAG}_report.json"
for f in "$W"/arms/sub_*.csv; do a=$(basename "$f" .csv); a=${a#sub_}; cp "$f" "$C/ma/sub_${TAG}_${a}_$S.csv"
  $PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$f', pd.read_parquet('$C/ans_$A.parquet')); d.to_parquet('oof/base_${S}_${TAG}_${a}.parquet', index=False); print('SCORED $S $TAG $a', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
done
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache" "$B/run/$R/tmp/multiarm"
