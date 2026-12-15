#!/bin/bash
# 11-27 Trust CV v3 (2c, PLAN.md): a public chain notebook unchanged in the box on cv2a / cv2b with BOTH known leaks of the CV removed:
#   (1) its learned scorers retrained without the CV queries' spectra and that set's hidden answers (kitlf_*_T, tools/kit_run.sh), and
#   (2) its spectral libraries MassBank and GNPS-full without that set's A2 + C3 structures (exp/2026-11-27/cv2lib.py, tag lf3<T>).
# CHAIN 505 = exp/2026-11-23/r505.ipynb (scorers v1, v80; datasets of lane_505lf.sh), 509 = exp/2026-11-25/r509.ipynb (v1, v80, v2, x1full; lane_509.sh).
# Scored -> oof/base_<set>_r<CHAIN>lf3.parquet; evidence kept in $B/run/r<CHAIN>lf3_<set>/work (fetch_ev.sh).
# usage (a worker job): bash exp/2026-11-27/lane_lf3.sh 505|509 cv2a|cv2b
set -u; CH=${1:-}; S=${2:-}; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
[[ "$CH" =~ ^(505|509)$ ]] && [[ "$S" =~ ^(cv2a|cv2b)$ ]] || { echo "lane_lf3: usage lane_lf3.sh 505|509 cv2a|cv2b" >&2; exit 2; }
B=${DBOX_BASE:-/var/tmp/casmi_base}; R=r${CH}lf3_$S; W=$B/run/$R/work; I=$B/in
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
if [ "$CH" = 505 ]; then NB=exp/2026-11-23/r505.ipynb; SRC=exp/2026-11-27/lane_505lf.sh; NEED="v1 v80"; ASM=exp/2026-11-27/kitlf_assemble.sh
  SUBS="sanpier__casmi-spectrum-model-v1=kitlf_v1_$S kernel__popwenman__casmi26-scorer-train-v80=kitlf_v80_$S"
else NB=exp/2026-11-25/r509.ipynb; SRC=exp/2026-11-25/lane_509.sh; NEED="v1 v80 x1"; ASM=exp/2026-11-27/kitlf_assemble509.sh
  SUBS="sanpier__casmi-spectrum-model-v1=kitlf_v1_$S kernel__popwenman__casmi26-scorer-train-v80=kitlf_v80_$S bgunshui__casmi26-scorer-v2-model=kitlf_v2_$S ishankarnick__casmi-scorer-x1full=kitlf_x1_$S"; fi
[ -f "$I/${GN}_lf3$S/CV2LIB_BUILT" ] && [ -d "$I/${MB}_lf3$S" ] || { echo "lane_lf3: no filtered libraries (exp/2026-11-27/cv2lib.py --tag lf3$S)" >&2; exit 2; }
SUBS="$SUBS $MB=${MB}_lf3$S $GN=${GN}_lf3$S"
# the dataset list of the chain's own lane (so the two never drift apart; $MB and $GN are the originals there, replaced through BASE_SUBST)
[ "$(grep -c '^EX="\$MB sanpier__casmi-spectrum-model-v1 \$GN ' $SRC)" = 1 ] || { echo "lane_lf3: no single EX line in $SRC" >&2; exit 2; }
EX=$(sed -n 's/^EX="\(.*\)"$/\1/p' $SRC); EX=${EX//\$MB/$MB}; EX=${EX//\$GN/$GN}
[[ "$EX" =~ ^[A-Za-z0-9_.\ -]+$ ]] || { echo "lane_lf3: bad EX $EX" >&2; exit 2; }
# wait (at most LF_WAIT_H hours, default 10) for this set's retrained scorers
ok() { for t in $NEED; do [ -f "$I/kitout_kitlf_${t}_$S/final_model.pt" ] || return 1; done; }
for i in $(seq $(( ${LF_WAIT_H:-10} * 30 ))); do ok && break; sleep 120; done
bash $ASM "$S" || exit 2
mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; cp $NB "$W/nb.ipynb"
echo "$(date '+%m-%d %H:%M:%S') start $R gpu ${CUDA_VISIBLE_DEVICES-} | SUBS $SUBS"
BASE_ONLY=1 BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" BASE_SUBST="$SUBS" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp; rc=$?
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$rc"
grep -ao "BUNDLE FALLBACK[^\"]*\|OURS BUNDLE READY[^\"]*\|\[vt\] scorers[^\"]*" "$W/nb_out.ipynb" 2>/dev/null | head -4
C=$HOME/kg/casmi/work/chain; mkdir -p oof; [ -f "$W/submission.csv" ] || { echo "no submission"; exit 3; }
cp "$W/submission.csv" "$C/sub_${CH}lf3_$S.csv"
$PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$W/submission.csv', pd.read_parquet('$C/ans_$S.parquet')); d.to_parquet('oof/base_${S}_r${CH}lf3.parquet', index=False); print('SCORED $S r${CH}lf3', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache"
