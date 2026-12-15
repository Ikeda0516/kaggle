#!/bin/bash
# 11-25 H-509 (PLAN.md): the 0.509 public notebook (ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products v3, exp/2026-11-25/r509.ipynb,
# md5 7d51eb90) unchanged in the box on one CV set; = the 0.505 notebook + a virtual natural-product tier (cell 23) + small edits (cells 3, 7, 15).
# Scored (tools/cvtest.py) -> oof/base_<set>_r509.parquet; the evidence files are kept (H-STACK on 0.509), big caches removed.
# usage (a worker job): bash exp/2026-11-25/lane_509.sh SET
set -u; S=$1; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
B=${DBOX_BASE:-/var/tmp/casmi_base}; R=r509_$S; W=$B/run/$R/work
mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; cp exp/2026-11-25/r509.ipynb "$W/nb.ipynb"
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
case $S in np2b2*) MB=${MB}_np2b; GN=${GN}_np2b2;; np3) MB=${MB}_np3; GN=${GN}_np3;; nk|nkf) MB=${MB}_nk; GN=${GN}_nk;; nk2*) MB=${MB}_nk2; GN=${GN}_nk2;; b1n*) MB=${MB}_b1n; GN=${GN}_b1n;; esac   # np3: E-32+ (build_np3.py); nk: 11-27 H-NK
A=$S; [ "$S" = np2b2f ] && A=np2b2   # the answers file (np2b2f is scored on ans_np2b2)
EX="$MB sanpier__casmi-spectrum-model-v1 $GN dmitriigluzdov__casmi26-fold-safe-fpnet taeyangg4__casmi26-fr3to25-clean dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark dmitriigluzdov__casmi26-pubchem-popularity-prior dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets bgunshui__casmi26-scorer-v2-model ishankarnick__casmi-scorer-x1full ishankarnick__casmi26-vt0 ishankarnick__casmi26-vtlp sanpier__catalogue-experiment-saner metric__rdkit-2026-3-3-wheel"
echo "$(date '+%m-%d %H:%M:%S') start $R gpu ${CUDA_VISIBLE_DEVICES-}"
BASE_ONLY=1 BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp; rc=$?
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$rc"
C=$HOME/kg/casmi/work/chain; mkdir -p oof; [ -f "$W/submission.csv" ] || { echo "no submission"; exit 3; }
cp "$W/submission.csv" "$C/sub_509_$S.csv"
$PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$W/submission.csv', pd.read_parquet('$C/ans_$A.parquet')); d.to_parquet('oof/base_${S}_r509.parquet', index=False); print('SCORED $S r509', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache"
