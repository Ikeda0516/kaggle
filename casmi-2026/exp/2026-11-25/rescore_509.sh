#!/bin/bash
# 11-26: r509_cv2b started (side g2) with the old lane_509.sh whose answers name A was inside a comment, so its scoring step fails.
# Wait for its end, then do the lane's last steps (score, clean the big caches). Run on DL-BoxII: nohup bash exp/2026-11-25/rescore_509.sh cv2b &
S=$1; cd ~/casmi; until grep -q "END r509_$S" logs/jobs_side/r509_$S.log 2>/dev/null; do sleep 300; done
W=/var/tmp/casmi_base/run/r509_$S/work; C=$HOME/kg/casmi/work/chain; A=$S; [ "$S" = np2b2f ] && A=np2b2
[ -f oof/base_${S}_r509.parquet ] && { echo "already scored"; exit 0; }
[ -f "$W/submission.csv" ] || { echo "no submission"; exit 3; }
cp "$W/submission.csv" "$C/sub_509_$S.csv"
PYTHONPATH=$HOME/casmi/pylib $HOME/ntl/.venv/bin/python -c "import sys,pandas as pd; sys.path.insert(0,'tools'); import cvtest as T; d=T.score('$W/submission.csv', pd.read_parquet('$C/ans_$A.parquet')); d.to_parquet('oof/base_${S}_r509.parquet', index=False); print('SCORED $S r509', round(d.rr.mean(),4), d.groupby('set').rr.mean().round(4).to_dict())"
rm -rf "$W"/external_reference_* "$W/work" "$W/ice_site" "$W/numba_cache"
