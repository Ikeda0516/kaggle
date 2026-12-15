#!/bin/bash
# 11-27 H-509LF (PLAN.md): the 0.509 notebook (exp/2026-11-25/r509.ipynb, md5 7d51eb90) unchanged in the box on cv2a / cv2b, with all four of
# its learned scorers retrained WITHOUT the CV queries' spectra and that set's hidden answers, mounted where the public ones go (BASE_SUBST):
#   sanpier v1 -> kitlf_v1_T, popwenman v80 -> kitlf_v80_T, bgunshui v2 -> kitlf_v2_T (= the v80 retrain: same recipe), x1full -> kitlf_x1_T.
# Assembled by exp/2026-11-27/kitlf_assemble509.sh. Scored -> oof/base_<set>_r509lf.parquet; evidence kept (as lane_505lf.sh).
# usage (a worker job): bash exp/2026-11-27/lane_509lf.sh cv2a|cv2b
set -u; S=$1; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
[[ "$S" =~ ^(cv2a|cv2b)$ ]] || { echo "lane_509lf: SET is cv2a or cv2b" >&2; exit 2; }
B=${DBOX_BASE:-/var/tmp/casmi_base}; R=r509lf_$S; W=$B/run/$R/work; TS=$S
# wait (at most LF_WAIT_H hours, default 10) for the three retrained scorers of this set
for i in $(seq $(( ${LF_WAIT_H:-10} * 30 ))); do
  [ -f "$B/in/kitout_kitlf_v1_$TS/final_model.pt" ] && [ -f "$B/in/kitout_kitlf_v80_$TS/final_model.pt" ] && [ -f "$B/in/kitout_kitlf_x1_$TS/final_model.pt" ] && break; sleep 120; done
bash exp/2026-11-27/kitlf_assemble509.sh "$TS" || exit 2
mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; cp exp/2026-11-25/r509.ipynb "$W/nb.ipynb"
# the dataset list of lane_509.sh, taken from that file so the two never drift apart ($MB and $GN are the cv2 originals there)
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
L=$(grep -c '^EX="\$MB sanpier__casmi-spectrum-model-v1 \$GN ' exp/2026-11-25/lane_509.sh); [ "$L" = 1 ] || { echo "lane_509lf: no single EX line in lane_509.sh" >&2; exit 2; }
EX=$(sed -n 's/^EX="\(.*\)"$/\1/p' exp/2026-11-25/lane_509.sh); EX=${EX//\$MB/$MB}; EX=${EX//\$GN/$GN}
[[ "$EX" =~ ^[A-Za-z0-9_.\ -]+$ ]] && [[ " $EX " == *" bgunshui__casmi26-scorer-v2-model "* ]] && [[ " $EX " == *" ishankarnick__casmi-scorer-x1full "* ]] || { echo "lane_509lf: bad EX $EX" >&2; exit 2; }
SUBS="sanpier__casmi-spectrum-model-v1=kitlf_v1_$TS kernel__popwenman__casmi26-scorer-train-v80=kitlf_v80_$TS bgunshui__casmi26-scorer-v2-model=kitlf_v2_$TS ishankarnick__casmi-scorer-x1full=kitlf_x1_$TS"
echo "$(date '+%m-%d %H:%M:%S') start $R gpu ${CUDA_VISIBLE_DEVICES-}"
BASE_ONLY=1 BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" BASE_SUBST="$SUBS" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp; rc=$?
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$rc"
grep -ao "BUNDLE FALLBACK[^\"]*\|OURS BUNDLE READY[^\"]*\|\[vt\] scorers[^\"]*" "$W/nb_out.ipynb" 2>/dev/null | head -4
C=$HOME/kg/casmi/work/chain; mkdir -p oof; [ -f "$W/submission.csv" ] || { echo "no submission"; exit 3; }
cp "$W/submission.csv" "$C/sub_509lf_$S.csv"
$PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$W/submission.csv', pd.read_parquet('$C/ans_$S.parquet')); d.to_parquet('oof/base_${S}_r509lf.parquet', index=False); print('SCORED $S r509lf', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache"
