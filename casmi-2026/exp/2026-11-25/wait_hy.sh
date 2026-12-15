#!/bin/bash
# 11-25 H-PC3D-2: when hy_d384_ft2's chainrank outputs arrive (feeder sync), compare its rerank with gft and run the stack with its 2 features
cd /mnt/c/Users/xlq/large/kg/casmi
until [ -f oof/flarechain_cand_hy_d384_ft2_505_cv2b.parquet ] && [ -f oof/flare_hy_d384_ft2__fr10k_wide_nobce_e8_C.parquet ]; do sleep 120; done; sleep 60
bash tools/dock.sh run python exp/2026-11-25/flcmp.py gft_d384_ft2 hy_d384_ft2 2>&1 | tail -5
bash tools/dock.sh run env STACK_FL=hy_d384_ft2 STACK_SEED=10 STACK_NSEED=5 STACK_TAG=_avg5_hy python exp/2026-11-24/stack505.py 2>&1 | grep -E "^formula|^keep1|rows|matches"
