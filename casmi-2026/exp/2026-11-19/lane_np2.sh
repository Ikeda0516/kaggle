#!/bin/bash
# 11-19 H-NP2 (PLAN.md): the 0.492 chain unchanged on one CV set, with MassBank and extlib replaced by copies without that set's A2 structures
# (exp/2026-11-19/np2_filter.py). usage (DL-BoxII): bash ~/casmi/exp/2026-11-19/lane_np2.sh cv2a 2  -> run r492np2_cv2a on GPU 2
S=$1; G=$2; T=${S#cv2}; cd ~/casmi || exit 1
R=/var/tmp/casmi_base/run/r492np2_$S/work; mkdir -p "$R"; find "$R" -mindepth 1 -maxdepth 1 ! -name nb.ipynb -exec rm -rf {} +
cp /var/tmp/casmi_base/run/$S/work/nb.ipynb "$R/nb.ipynb"
SUB="samartalwar__casmi-2026-spectral-library-massbankharmonized=samartalwar__casmi-2026-spectral-library-massbankharmonized_np2$T takumuhata__casmi26-extlib=takumuhata__casmi26-extlib_np2$T"
echo "$(date '+%m-%d %H:%M:%S') start r492np2_$S gpu $G"
CUDA_VISIBLE_DEVICES=$G BASE_SUBST="$SUB" BASE_HOURS=11 DBOX_NUMBA_THREADS=16 bash tools/base_run.sh r492np2_$S ${S}_comp
echo "$(date '+%m-%d %H:%M:%S') end r492np2_$S rc=$?"
