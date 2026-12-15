#!/bin/bash
# 11-26 H-MULTIARM-2 Public check (PLAN.md 13:20): wait for casmi-own-ma2 v1 to finish on Kaggle, count today's (UTC) submissions, submit it.
cd /mnt/c/Users/xlq/large/kg/casmi
K="bash tools/dock.sh run kaggle"
for i in $(seq 120); do
  s=$($K kernels status ikeda0516/casmi-own-ma2 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z_]*\|"[a-z]*"' | tail -1)
  echo "$(date '+%m-%d %H:%M') $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*) echo "kernel failed"; exit 2;; esac
  sleep 300
done
d=$(date -u +%Y-%m-%d); n=$($K competitions submissions enveda-CASMI26-molecule-id-mass-spectra --csv 2>/dev/null | grep -c ",$d ")
echo "submissions today (UTC $d): $n"
[ "$n" -lt 5 ] || { echo "no slot left"; exit 3; }
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k ikeda0516/casmi-own-ma2 -v 1 -f submission.csv -m "own: H-MULTIARM-2 p0_apx6_nn02 on 0.505 kozykappa (PHYSICAL False, K_PEAKS 6, NNET_LAM 0.2; CV +0.0052 2.9SE, EXP-097)" 2>&1 | grep -v -i "warn\|outdated"
