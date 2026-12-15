#!/bin/bash
# 11-25 E-32+ / H-STACK external check 2: after the local r505n_np3 lane, copy its evidence and score H-STACK (trained on cv2a+cv2b) on np3 once.
cd /mnt/c/Users/xlq/large/kg/casmi; until grep -qxF r505n_np3b jobq/local_lanes.done; do sleep 300; done
W=/home/yuma/kg/casmi/casmi_base/run/r505n_np3/work; C=/home/yuma/kg/casmi/work/chain; mkdir -p $C/ev/w505_np3 $C/ev/var_505_np3
cp $W/{neural_ours,neural_public,frozen_candidate_evidence}.parquet $C/ev/w505_np3/ && cp $W/variants/submission_*.csv $C/ev/var_505_np3/ || exit 1
bash tools/dock.sh run env STACK_NOFL=1 STACK_EXT=np3 STACK_SEED=10 STACK_NSEED=5 python exp/2026-11-24/stack505.py 2>&1 | grep -E "EXT|Error"
