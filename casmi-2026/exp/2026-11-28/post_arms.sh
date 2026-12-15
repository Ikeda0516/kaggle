#!/bin/bash
# 11-28 (PLAN.md 登録 H-TRIP): after a multi-arm chain run (lane_multi.sh / lane_multi509.sh / lane_lf3_multi*.sh) on DL-BoxII: wait (<= WAIT_H
# hours) for its arm submissions, copy its evidence (neural_ours.parquet) next to them, score every arm alone and with tools/p5drop.py
# (exp/2026-11-28/arms_p5.py) and rebuild oof/auto_report.md (exp/2026-11-28/auto_report.py).   usage: post_arms.sh TAG SET   (SET as the
# submission files name it: b1n2, nkf, cv2alf3 ...; the run directory is ma_<TAG>_<SET>)
set -u; TAG=$1; S=$2; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
C=$HOME/kg/casmi/work/chain; W=/var/tmp/casmi_base/run/ma_${TAG}_$S/work
for i in $(seq $(( ${WAIT_H:-0} * 30 ))); do ls $C/ma/sub_${TAG}_base_$S.csv >/dev/null 2>&1 && [ -f "$W/neural_ours.parquet" ] && break; sleep 120; done
[ -f $C/ma/sub_${TAG}_base_$S.csv ] || { echo "post_arms: no arm submissions for $TAG $S"; exit 3; }
mkdir -p $C/ev/w${TAG}_$S && cp "$W/neural_ours.parquet" $C/ev/w${TAG}_$S/ || exit 3
CASMI_REPO=$PWD $PY exp/2026-11-28/arms_p5.py $TAG $S && CASMI_REPO=$PWD $PY exp/2026-11-28/auto_report.py && echo "post_arms $TAG $S done"
