#!/bin/bash
# 11-26 H-ADDUCTPRIOR (PLAN.md): train the adduct-set MLP on the train timsTOF (CV answers removed), then rerank the 0.505 chain's 25
# inside each formula on cv2a, cv2b, np2b2f, np3 (lam grid; lam picked on cv2a only). usage (a lane job): bash exp/2026-11-26/lane_adp.sh
set -u; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
B=${DBOX_BASE:-/var/tmp/casmi_base}/in; C=$HOME/kg/casmi/work/chain; MD=$HOME/kg/casmi/work/adp/v1; mkdir -p oof
$PY tools/adductprior.py train --train $B/comp_full/train.parquet --out $MD --exclude $C/ans_cv2a.parquet,$C/ans_cv2b.parquet,$C/ans_np2b.parquet,$C/ans_np2b2.parquet,$C/ans_np3.parquet || exit 1
for S in cv2a cv2b np2b2f np3; do
  A=$S; [ "$S" = np2b2f ] && A=np2b2
  $PY tools/adductprior.py score --model $MD --sub $C/sub_505_$S.csv --test $B/${S}_comp/test.parquet --answers $C/ans_$A.parquet --tag 505_$S --tmp /var/tmp/casmi_base/adp_tmp || exit 1
done
