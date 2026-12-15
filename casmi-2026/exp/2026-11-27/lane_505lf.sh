#!/bin/bash
# 11-27 Trust CV v3 (PLAN.md): the 0.505 notebook (exp/2026-11-23/r505.ipynb, md5 f6993570) unchanged in the box on one CV set, but with the chain's
# learned scorers retrained WITHOUT the CV queries' spectra and the hidden CV answers (tools/trainlf.py + tools/kit_run.sh, assembled by
# exp/2026-11-27/kitlf_assemble.sh) mounted where the public ones go (BASE_SUBST). Scored -> oof/base_<set>_r505lf.parquet; evidence kept.
# 11-27 21:35: the scorers are trained per CV set on that set's own train (cv2a_comp / cv2b_comp: cv2a and cv2b share the 250 np-examples
# structures with A1 and A2 swapped, so one model without both A2 sets would also lose the A1 structures). np3 (not in train) uses the cv2a ones.
# usage (a worker job): bash exp/2026-11-27/lane_505lf.sh SET
set -u; S=$1; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
B=${DBOX_BASE:-/var/tmp/casmi_base}; R=r505lf_$S; W=$B/run/$R/work; TS=$S; [ "$S" = cv2b ] || TS=cv2a
# wait (at most LF_WAIT_H hours, default 10) for both retrained scorers: the lanes are queued while tools/kit_run.sh is still training
for i in $(seq $(( ${LF_WAIT_H:-10} * 30 ))); do [ -f "$B/in/kitout_kitlf_v1_$TS/final_model.pt" ] && [ -f "$B/in/kitout_kitlf_v80_$TS/final_model.pt" ] && break; sleep 120; done
bash exp/2026-11-27/kitlf_assemble.sh "$TS" || exit 2
mkdir -p "$W"; find "$W" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; cp exp/2026-11-23/r505.ipynb "$W/nb.ipynb"
MB=samartalwar__casmi-2026-spectral-library-massbankharmonized; GN=taeyangg4__casmi26-extlib-gnps-full
case $S in np2b2*) MB=${MB}_np2b; GN=${GN}_np2b2;; np3) MB=${MB}_np3; GN=${GN}_np3;; esac
A=$S; [ "$S" = np2b2f ] && A=np2b2
EX="$MB sanpier__casmi-spectrum-model-v1 $GN dmitriigluzdov__casmi26-fold-safe-fpnet taeyangg4__casmi26-fr3to25-clean dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark dmitriigluzdov__casmi26-pubchem-popularity-prior dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets sanpier__catalogue-experiment-saner metric__rdkit-2026-3-3-wheel"
SUBS="sanpier__casmi-spectrum-model-v1=kitlf_v1_$TS kernel__popwenman__casmi26-scorer-train-v80=kitlf_v80_$TS"
echo "$(date '+%m-%d %H:%M:%S') start $R gpu ${CUDA_VISIBLE_DEVICES-}"
BASE_ONLY=1 BASE_HOURS=11 BASE_EXTRA="$EX" BASE_KERNELS="popwenman__casmi26-scorer-train-v80" BASE_SUBST="$SUBS" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh $R ${S}_comp; rc=$?
echo "$(date '+%m-%d %H:%M:%S') end $R rc=$rc"
grep -ao "BUNDLE FALLBACK[^\"]*" "$W/nb_out.ipynb" 2>/dev/null | head -2
C=$HOME/kg/casmi/work/chain; mkdir -p oof; [ -f "$W/submission.csv" ] || { echo "no submission"; exit 3; }
cp "$W/submission.csv" "$C/sub_505lf_$S.csv"
$PY -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$W/submission.csv', pd.read_parquet('$C/ans_$A.parquet')); d.to_parquet('oof/base_${S}_r505lf.parquet', index=False); print('SCORED $S r505lf', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache"
