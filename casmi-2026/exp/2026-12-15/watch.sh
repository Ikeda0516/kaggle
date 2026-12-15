#!/bin/bash
# 12-15: the hourly check before the deadline (list only, nothing is submitted): the two selected, the best public notebooks, cosmorin-type new titles by date, our last submissions.
cd "$(dirname "$0")/../.." || exit 1
date '+%m-%d %H:%M'
tools/dock.sh run python exp/2026-12-14/selected.py 2>&1 | grep -A3 "== SUBMISSION_GROUP_SELECTED"
tools/dock.sh run python tools/autosub.py --top 5 2>&1 | grep -v Warning | tail -6
echo "--- newest public notebooks with a score in the title"
# a notebook without the competition attached (cosmorin's 0.535, 12-14) is not in the Code tab: search by words
for q in casmi26 casmi enveda; do tools/dock.sh run kaggle kernels list --search $q --sort-by dateRun --page-size 100 --csv 2>&1; done | grep -E "0[._-]5[3-9]" | grep -E ",2026-12-1[45] " | sort -u | cut -c1-200
echo "--- subs"; tools/dock.sh run python exp/2026-12-12/kops.py subs 2 2>&1 | grep "^20" | cut -c1-110; tail -1 logs/pub_12h.log
