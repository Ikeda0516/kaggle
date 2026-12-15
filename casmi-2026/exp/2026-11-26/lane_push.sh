#!/bin/bash
# 11-26 H-STACK-DIAG (PLAN.md): the H-STACK kernel scored Public 0.416 (0.505 expected). Run the EXACT pushed notebook
# (work/kpush/casmi-own-stack505/casmi-own-stack505.ipynb, the stack weights mounted as on Kaggle) on one CV set end to end, then score
# submission_before_post.csv (= the chain) and submission.csv (= after the stack cell) and print the cell's own line.
# usage (a lane job): bash exp/2026-11-26/lane_push.sh SET
set -u; S=$1; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
B=${DBOX_BASE:-/var/tmp/casmi_base}; R=push_$S; W=$B/run/$R/work
mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; cp $HOME/kg/casmi/work/kpush/casmi-own-stack505/casmi-own-stack505.ipynb "$W/nb.ipynb"
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
case $S in np2b2*) MB=${MB}_np2b; GN=${GN}_np2b2;; np3) MB=${MB}_np3; GN=${GN}_np3;; esac
A=$S; [ "$S" = np2b2f ] && A=np2b2
EX="$MB sanpier__casmi-spectrum-model-v1 $GN dmitriigluzdov__casmi26-fold-safe-fpnet taeyangg4__casmi26-fr3to25-clean dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark dmitriigluzdov__casmi26-pubchem-popularity-prior dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets sanpier__catalogue-experiment-saner metric__rdkit-2026-3-3-wheel ikeda0516__casmi-stack505-w"
echo "$(date '+%m-%d %H:%M:%S') start $R gpu ${CUDA_VISIBLE_DEVICES-}"
BASE_ONLY=1 BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp; rc=$?
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$rc"
grep -o "own post-processing[^\"]*" "$W/nb_out.ipynb" | head -3
C=$HOME/kg/casmi/work/chain; mkdir -p oof; [ -f "$W/submission.csv" ] || { echo "no submission"; exit 3; }
for f in submission_before_post submission; do
  [ -f "$W/$f.csv" ] || { echo "no $f.csv"; continue; }
  $PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$W/$f.csv', pd.read_parquet('$C/ans_$A.parquet')); d.to_parquet('oof/push_${S}_$f.parquet', index=False); print('SCORED $S $f', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
done
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache"
