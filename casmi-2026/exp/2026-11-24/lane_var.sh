#!/bin/bash
# 11-24 H-SW505 (PLAN.md): one switch variant of the 0.505 public notebook (exp/2026-11-23/r505.ipynb, tools/nbvar.py) on one CV set in the box,
# mounts exactly as exp/2026-11-23/lane_505.sh; then scored against the answers (tools/cvtest.py score) -> oof/base_<set>_<variant>.parquet
# (collected by casmi_feed) and the submission kept as ~/kg/casmi/work/chain/sub_<variant>_<set>.csv; the 2.4 GB work dir is removed.
# usage (a worker job; CUDA_VISIBLE_DEVICES set by tools/worker.sh): bash exp/2026-11-24/lane_var.sh SET VARIANT [VARIANTS_TSV]
set -u; S=$1; V=$2; F=${3:-exp/2026-11-24/sw505.tsv}; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
B=${DBOX_BASE:-/var/tmp/casmi_base}; R=sw_${V}_$S; W=$B/run/$R/work
mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
$PY tools/nbvar.py exp/2026-11-23/r505.ipynb "$W/nb.ipynb" --variant "$V" --file "$F" || exit 2
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
case $S in np2b2*) MB=${MB}_np2b; GN=${GN}_np2b2;; esac; A=$S; [ "$S" = np2b2f ] && A=np2b2   # np2b2f: H-NP2FIX
EX="$MB sanpier__casmi-spectrum-model-v1 $GN dmitriigluzdov__casmi26-fold-safe-fpnet taeyangg4__casmi26-fr3to25-clean dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark dmitriigluzdov__casmi26-pubchem-popularity-prior dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets sanpier__catalogue-experiment-saner metric__rdkit-2026-3-3-wheel"
echo "$(date '+%m-%d %H:%M:%S') start $R gpu ${CUDA_VISIBLE_DEVICES-}"
BASE_ONLY=1 BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp; rc=$?
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$rc"
C=$HOME/kg/casmi/work/chain; [ -s "$W/submission.csv" ] || { echo "no submission.csv"; exit 3; }
cp "$W/submission.csv" "$C/sub_${V}_$S.csv"; mkdir -p oof
$PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$C/sub_${V}_$S.csv', pd.read_parquet('$C/ans_$A.parquet')); d.to_parquet('oof/base_${S}_$V.parquet', index=False); print('SCORED $R', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())" || exit 4
# keep the small per-candidate evidence (~60 MB: candidate_audit, eng_lists, variants/, ...) for H-STACK; drop the big caches
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache"
