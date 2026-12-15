#!/bin/bash
# 11-28 H-CONTRAST-PUB (PLAN.md 13:03): wait for each kernel's run on Kaggle, count today's (UTC) submissions, submit it if a slot is left.
# usage: wait_submit_ct.sh SLUG "MESSAGE"
cd /mnt/c/Users/xlq/large/kg/casmi; K="bash tools/dock.sh run kaggle"; SL=$1; MSG=$2
for i in $(seq 120); do
  s=$($K kernels status ikeda0516/$SL 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z_]*\|"[a-z]*"' | tail -1)
  echo "$(date '+%m-%d %H:%M') $SL $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*) echo "kernel failed"; exit 2;; esac
  sleep 300
done
d=$(date -u +%Y-%m-%d); n=$($K competitions submissions enveda-CASMI26-molecule-id-mass-spectra --csv 2>/dev/null | grep -c ",$d ")
echo "submissions today (UTC $d): $n"
[ "$n" -lt 5 ] || { echo "no slot left"; exit 3; }
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ikeda0516/$SL -v 1 -f submission.csv -m "$MSG" 2>&1 | grep -v -i "warn\|outdated"
