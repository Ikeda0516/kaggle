#!/bin/bash
# 11-27 Trust CV v3: copy a finished chain run's evidence from DL-BoxII (lanes keep neural_ours/neural_public.parquet, variants/ and
# submission.csv in $B/run/<RUN>/work) to work/chain as TAG, then run exp/2026-11-27/v3check.py on it.
# usage: fetch_ev.sh RUN TAG SET     e.g. fetch_ev.sh r505lf_cv2a 505lf cv2a   (generalizes fetch509.sh)
set -eu; RUN=$1; TAG=$2; S=$3
[[ "$RUN" =~ ^[A-Za-z0-9_]+$ ]] && [[ "$TAG" =~ ^[A-Za-z0-9]+$ ]] && [[ "$S" =~ ^(cv2a|cv2b|np3|np2b2f|nk|nkf|nk2|nk2f|b1n|b1nf)$ ]] || { echo "fetch_ev: bad arguments" >&2; exit 2; }
C=/home/yuma/kg/casmi/work/chain; W=/var/tmp/casmi_base/run/$RUN/work
mkdir -p $C/ev/w${TAG}_$S $C/ev/var_${TAG}_$S
rsync -a dlbox:$W/{neural_ours,neural_public}.parquet $C/ev/w${TAG}_$S/
rsync -a --delete dlbox:$W/variants/ $C/ev/var_${TAG}_$S/
rsync -a dlbox:$W/submission.csv $C/sub_${TAG}_$S.csv
cd /mnt/c/Users/xlq/large/kg/casmi && mkdir -p logs/v3check && bash tools/dock.sh run python exp/2026-11-27/v3check.py $S $TAG > logs/v3check/${TAG}_$S.log 2>&1; grep "^V3" logs/v3check/${TAG}_$S.log | grep -E "ALL|WV1|SKIP|note"
