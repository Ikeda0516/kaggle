#!/bin/bash
# 11-18 H-495 (PLAN.md): the 0.495 notebook unchanged in the box on one CV set, in its own tmux lane on DL-BoxII (the workers keep the FLARE jobs).
# usage (DL-BoxII): bash ~/casmi/exp/2026-11-18/lane_495.sh cv2a 0 1   -> run r495_cv2a, main GPU 0, FRIGID GPU 1
# 12-16: copied from DL-BoxII, where it was the only copy (the old folder names: RENAMES.tsv).
S=$1; G=$2; G2=$3; cd ~/casmi || exit 1
W=/var/tmp/casmi_base/run/r495_$S/work; find "$W" -mindepth 1 -maxdepth 1 ! -name nb.ipynb -exec rm -rf {} +   # a clean working directory
# exactly the dataset_sources of its kernel-metadata.json (BASE_ONLY=1: nothing else is mounted)
EX="sanpier__casmi-spectrum-model-v1 dmitriigluzdov__casmi26-fold-safe-fpnet dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark dmitriigluzdov__casmi26-pubchem-popularity-prior dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets heliosli__casmi26-rr-v3 heliosli__casmi26-analyticon-megx heliosli__casmi26-frigid-e1 heliosli__casmi26-joint-ranker heliosli__casmi26-m5-v2d heliosli__casmi26-pxv2-deploy heliosli__casmi26-rt-np sanpier__catalogue-experiment-saner"
echo "$(date '+%m-%d %H:%M:%S') start r495_$S gpu $G,$G2"
BASE_ONLY=1 CUDA_VISIBLE_DEVICES=$G BASE_GPU2=$G2 BASE_HOURS=11 BASE_EXTRA="$EX" DBOX_NUMBA_THREADS=16 bash tools/base_run.sh r495_$S ${COMP:-${S}_comp}
echo "$(date '+%m-%d %H:%M:%S') end r495_$S rc=$?"
