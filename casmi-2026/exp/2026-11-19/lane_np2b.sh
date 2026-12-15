#!/bin/bash
# 11-19 H-NP2b (PLAN.md): the 0.492 chain unchanged on np2b_comp (MassBank natural products unseen by public models; exp/2026-11-19/build_np2b.py)
# with MassBank and extlib replaced by copies without those structures. usage (DL-BoxII): bash ~/casmi/exp/2026-11-19/lane_np2b.sh 0
G=$1; cd ~/casmi || exit 1
R=/var/tmp/casmi_base/run/r492np2b/work; mkdir -p "$R"; find "$R" -mindepth 1 -maxdepth 1 ! -name nb.ipynb -exec rm -rf {} +
cp /var/tmp/casmi_base/run/cv2a/work/nb.ipynb "$R/nb.ipynb"
SUB="samartalwar__casmi-2026-spectral-library-massbankharmonized=samartalwar__casmi-2026-spectral-library-massbankharmonized_np2b takumuhata__casmi26-extlib=takumuhata__casmi26-extlib_np2b"
echo "$(date '+%m-%d %H:%M:%S') start r492np2b gpu $G"
CUDA_VISIBLE_DEVICES=$G BASE_SUBST="$SUB" BASE_HOURS=11 DBOX_NUMBA_THREADS=16 bash tools/base_run.sh r492np2b np2b_comp
echo "$(date '+%m-%d %H:%M:%S') end r492np2b rc=$?"
