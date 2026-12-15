#!/bin/bash
# 11-21 H-TRAINRET (PLAN.md): the public trainret notebook unchanged in the box on CV sets. usage: lane_trainret.sh GPU SET [SET...]
# SET: cv2a | cv2b | np2b (np2b uses the MassBank / extlib copies without the np2b structures, like lane_np2b.sh)
G=$1; shift; cd ~/casmi || exit 1
for S in "$@"; do
  R=/var/tmp/casmi_base/run/trr_$S/work; mkdir -p "$R"; find "$R" -mindepth 1 -maxdepth 1 ! -name nb.ipynb -exec rm -rf {} +
  cp ~/casmi/exp/2026-11-21/trainret.ipynb "$R/nb.ipynb"
  SUB=""; [ "$S" = np2b ] && SUB="samartalwar__casmi-2026-spectral-library-massbankharmonized=samartalwar__casmi-2026-spectral-library-massbankharmonized_np2b takumuhata__casmi26-extlib=takumuhata__casmi26-extlib_np2b"
  echo "$(date '+%m-%d %H:%M:%S') start trr_$S gpu $G"
  CUDA_VISIBLE_DEVICES=$G BASE_SUBST="$SUB" BASE_HOURS=11 DBOX_NUMBA_THREADS=16 bash tools/base_run.sh trr_$S ${S}_comp
  echo "$(date '+%m-%d %H:%M:%S') end trr_$S rc=$?"
done
