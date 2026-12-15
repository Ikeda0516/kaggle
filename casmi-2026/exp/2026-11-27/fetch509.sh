#!/bin/bash
# 11-27 H-STACK-509-PREP: copy a finished r509 run's evidence (exp/2026-11-25/lane_509.sh keeps it) from DL-BoxII to work/chain/ev, then score
# the stacknovel cell on it (exp/2026-11-27/stack509.py). usage: fetch509.sh SET
set -eu; S=$1; C=/home/yuma/kg/casmi/work/chain; W=/var/tmp/casmi_base/run/r509_$S/work
mkdir -p $C/ev/w509_$S $C/ev/var_509_$S
rsync -a dlbox:$W/{neural_ours,neural_public}.parquet $C/ev/w509_$S/
rsync -a dlbox:$W/variants/ $C/ev/var_509_$S/
rsync -a dlbox:$W/submission.csv $C/sub_509_$S.csv
cd /mnt/c/Users/xlq/large/kg/casmi && bash tools/dock.sh run python exp/2026-11-27/stack509.py $S 509 2>&1 | grep -E "STACKNOVEL|H-STACK-NOVEL|own post|Error|error" | tail -8
