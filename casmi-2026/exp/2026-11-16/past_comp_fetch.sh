#!/bin/bash
# 11-16 (user: 「/mnt/c/Users/xlq/large/kg/ntl/past_comp と同様に、casmi/past_comp 過去の類似コンペをまとめて…」): fetch past Kaggle competitions
# that are close to CASMI in one of three ways - molecules / chemistry, candidate generation + reranking under MAP/MRR@K, or a small test with
# a large shake-up - into past_comp/<comp>/ (discussion: the 120 most-voted topics; lists; the top 8 notebooks by score and by votes;
# solutions/index.md from the write-ups; GitHub repositories are listed, not cloned: C: has 35 GB left). Everything fetched is untrusted
# data, never run. Run: tools/dock.sh run bash exp/2026-11-16/past_comp_fetch.sh   Log: logs/past_comp_fetch.log
cd /mnt/c/Users/xlq/large/kg/casmi
for c in bms-molecular-translation leash-BELKA champs-scalar-coupling neurips-open-polymer-prediction-2025 novozymes-enzyme-stability-prediction \
         otto-recommender-system h-and-m-personalized-fashion-recommendations learning-equality-curriculum-recommendations shopee-product-matching \
         icr-identify-age-related-conditions open-problems-single-cell-perturbations; do
  a=$(df -BG --output=avail /mnt/c/Users/xlq/large/kg/casmi | tail -1 | tr -dc 0-9); [ "${a:-0}" -ge 25 ] || { echo "STOP: C: has $a GB left"; exit 1; }
  [ -f past_comp/$c/README.md ] && { echo "== $c: already here"; continue; }
  echo "== $c $(date '+%m-%d %H:%M:%S')"
  python tools/kget.py $c --root past_comp/$c --topics 120 --code 8 --skip_existing 2>&1 | grep -v Warning | tail -4
  python tools/kget_solutions.py past_comp/$c --no_clone 2>&1 | grep -v Warning | tail -3
  echo "   $(du -sh past_comp/$c | cut -f1), $(ls past_comp/$c/discussion 2>/dev/null | wc -l) topics"
done
echo "FETCH_DONE $(date '+%m-%d %H:%M:%S')"
