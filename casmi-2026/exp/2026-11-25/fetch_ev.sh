#!/bin/bash
# 11-25 H-STACK external check: copy the 0.505 chain's evidence of a finished multi-arm run (base arm) on DL-BoxII to work/chain/ev
# usage: fetch_ev.sh SET RUN   e.g. fetch_ev.sh np2b2f ma_ma1g1_np2b2f
set -eu; S=$1; R=$2; C=/home/yuma/kg/casmi/work/chain; W=/var/tmp/casmi_base/run/$R/work
mkdir -p $C/ev/w505_$S $C/ev/var_505_$S
rsync -a dlbox:$W/{effective_query_spectra,frozen_candidate_evidence,neural_candidate_features,neural_ours,neural_public,outsider_evidence,outsider_neural_features}.parquet $C/ev/w505_$S/
rsync -a dlbox:$W/variants/ $C/ev/var_505_$S/
rsync -a dlbox:$W/arms/sub_base.csv $C/sub_505_$S.csv
ls -la $C/ev/w505_$S $C/ev/var_505_$S $C/sub_505_$S.csv
