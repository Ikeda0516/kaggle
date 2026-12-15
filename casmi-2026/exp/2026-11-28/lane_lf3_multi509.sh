#!/bin/bash
# 11-28 H-510CV (PLAN.md): the 0.509 notebook (exp/2026-11-25/r509.ipynb, scorers v1 v80 v2 x1full) with many post-processing arms (tools/multiarm.py, as exp/2026-11-24/lane_multi.sh) on the
# LEAK-FREE cv2a / cv2b of exp/2026-11-27/lane_lf3.sh (scorers retrained without the CV queries, MassBank / GNPS-full without the set's A2+C3).
# Each arm's submission is scored -> oof/base_<set>lf3_<TAG>_<arm>.parquet; work/chain/ma/sub_<TAG>_<arm>_<set>lf3.csv; evidence kept in the run dir.
# usage (a worker job): bash exp/2026-11-28/lane_lf3_multi.sh cv2a|cv2b ARMS_TSV TAG
set -u; S=${1:-}; F=${2:-}; TAG=${3:-}; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
[[ "$S" =~ ^(cv2a|cv2b)$ ]] && [ -f "$F" ] && [[ "$TAG" =~ ^[a-z0-9]+$ ]] || { echo "lane_lf3_multi: usage SET ARMS_TSV TAG" >&2; exit 2; }
B=${DBOX_BASE:-/var/tmp/casmi_base}; R=ma_${TAG}_${S}lf3; W=$B/run/$R/work; I=$B/in
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full; SRC=exp/2026-11-25/lane_509.sh
SUBS="sanpier__casmi-spectrum-model-v1=kitlf_v1_$S kernel__popwenman__casmi26-scorer-train-v80=kitlf_v80_$S bgunshui__casmi26-scorer-v2-model=kitlf_v2_$S ishankarnick__casmi-scorer-x1full=kitlf_x1_$S $MB=${MB}_lf3$S $GN=${GN}_lf3$S"
[ -f "$I/${GN}_lf3$S/CV2LIB_BUILT" ] && [ -d "$I/${MB}_lf3$S" ] || { echo "lane_lf3_multi: no filtered libraries" >&2; exit 2; }
for t in v1 v80 x1; do [ -f "$I/kitout_kitlf_${t}_$S/final_model.pt" ] || { echo "lane_lf3_multi: no retrained scorer $t" >&2; exit 2; }; done
[ "$(grep -c '^EX="\$MB sanpier__casmi-spectrum-model-v1 \$GN ' $SRC)" = 1 ] || { echo "lane_lf3_multi: no single EX line in $SRC" >&2; exit 2; }
EX=$(sed -n 's/^EX="\(.*\)"$/\1/p' $SRC); EX=${EX//\$MB/$MB}; EX=${EX//\$GN/$GN}; [[ "$EX" =~ ^[A-Za-z0-9_.\ -]+$ ]] || { echo "bad EX" >&2; exit 2; }
bash exp/2026-11-27/kitlf_assemble509.sh "$S" || exit 2
mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; rm -rf "$B/run/$R/tmp/multiarm"
$PY tools/multiarm.py build exp/2026-11-25/r509.ipynb "$W/nb.ipynb" --arms "$F" || exit 2
echo "$(date '+%m-%d %H:%M:%S') start $R gpu ${CUDA_VISIBLE_DEVICES-}"
BASE_ONLY=1 BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" BASE_SUBST="$SUBS" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp; rc=$?
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$rc"
C=$HOME/kg/casmi/work/chain; mkdir -p oof "$C/ma"; ls "$W"/arms/sub_*.csv >/dev/null 2>&1 || { echo "no arms"; exit 3; }
cp "$W"/arms/arms_report.json "oof/ma_${S}lf3_${TAG}_report.json"
for f in "$W"/arms/sub_*.csv; do a=$(basename "$f" .csv); a=${a#sub_}; cp "$f" "$C/ma/sub_${TAG}_${a}_${S}lf3.csv"
  $PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$f', pd.read_parquet('$C/ans_$S.parquet')); d.to_parquet('oof/base_${S}lf3_${TAG}_${a}.parquet', index=False); print('SCORED ${S}lf3 $TAG $a', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
done
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache" "$B/run/$R/tmp/multiarm"
