#!/bin/bash
# 11-24 H-506 (PLAN.md): the 0.506 public notebook (pablodiegoo/enveda-casmi26-starter-notebook v29, exp/2026-11-24/r506.ipynb) unchanged in the
# box on one CV set, mounting exactly its dataset_sources and kernel_sources. usage (DL-BoxII): bash ~/casmi/exp/2026-11-24/lane_506.sh cv2a 0
S=$1; G=$2; T=${3:-}; cd ~/casmi || exit 1   # T=f: extlib2 without the cv2a+cv2b A answers (extlib2_filter.py)
R=r506${T}_$S; W=/var/tmp/casmi_base/run/$R/work; mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; cp ~/casmi/exp/2026-11-24/r506.ipynb "$W/nb.ipynb"
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
if [ "$S" = np2b2 ]; then MB=${MB}_np2b; GN=${GN}_np2b2; fi   # copies without the np2b2 structures (extlib2 is off in this notebook)
EX="$MB sanpier__casmi-spectrum-model-v1 $GN dmitriigluzdov__casmi26-fold-safe-fpnet taeyangg4__casmi26-fr3to25-clean dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark dmitriigluzdov__casmi26-pubchem-popularity-prior dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets prvsiyan__casmi26-self-trained-scorer-seeds nakhun__casmi26-extlib2$([ "$T" = f ] && echo _cv2) sanpier__catalogue-experiment-saner qwertykeypadapple__casmi26-lotus-candidates metric__rdkit-2026-3-3-wheel"
echo "$(date '+%m-%d %H:%M:%S') start $R gpu $G"
BASE_ONLY=1 CUDA_VISIBLE_DEVICES=$G BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="alexchilton__casmi26-scorer-train-v80" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$?"
