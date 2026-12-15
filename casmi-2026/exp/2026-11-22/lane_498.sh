#!/bin/bash
# 11-22 H-498 (PLAN.md): the 0.498 public notebook (ozertuu/0-498-casmi26-dual-neural-physical-isomer, exp/2026-11-22/r498.ipynb) unchanged in
# the box on one CV set, mounting exactly its dataset_sources and kernel_sources. usage (DL-BoxII): bash ~/casmi/exp/2026-11-22/lane_498.sh cv2a 0
# np2b2: MassBank, extlib-gnps-full replaced by copies without the np2b2 structures (np2_filter.py / gnps_np2b2.py)
S=$1; G=$2; cd ~/casmi || exit 1
W=/var/tmp/casmi_base/run/r498_$S/work; mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; cp ~/casmi/exp/2026-11-22/r498.ipynb "$W/nb.ipynb"
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
if [ "$S" = np2b2 ]; then MB=${MB}_np2b; GN=${GN}_np2b2; fi
EX="$MB sanpier__casmi-spectrum-model-v1 $GN dmitriigluzdov__casmi26-fold-safe-fpnet taeyangg4__casmi26-fr3to25-clean dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark dmitriigluzdov__casmi26-pubchem-popularity-prior dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets sanpier__catalogue-experiment-saner metric__rdkit-2026-3-3-wheel"
echo "$(date '+%m-%d %H:%M:%S') start r498_$S gpu $G"
BASE_ONLY=1 CUDA_VISIBLE_DEVICES=$G BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh r498_$S ${S}_comp
echo "$(date '+%m-%d %H:%M:%S') end r498_$S rc=$?"
