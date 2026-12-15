#!/bin/bash
# 11-24 user 「常に4つのGPUが有効活用できるように」: mirror the public-chain inputs of DL-BoxII's /var/tmp/casmi_base (the ones lane_505.sh /
# lane_498 / lane_506 mount, + env + the CV sets) to the local ext4 (696 GB free) so the local A5000 can run chain lanes too (DBOX_BASE).
set -euo pipefail
L=/home/yuma/kg/casmi/casmi_base; mkdir -p $L/in
rsync -a --no-links dlbox:/var/tmp/casmi_base/env/ $L/env/
for d in casmi_data comp_full cv2a_comp cv2b_comp np2b2_comp samartalwar__casmi-2026-spectral-library-massbankharmonized samartalwar__casmi-2026-spectral-library-massbankharmonized_np2b \
  sanpier__casmi-spectrum-model-v1 taeyangg4__casmi26-extlib-gnps-full taeyangg4__casmi26-extlib-gnps-full_np2b2 takumuhata__casmi26-extlib takumuhata__casmi26-extlib_np2b \
  dmitriigluzdov__casmi26-fold-safe-fpnet taeyangg4__casmi26-fr3to25-clean dmitriigluzdov__casmi26-natural-product-knowledge-table \
  dmitriigluzdov__casmi26-natural-product-panel-benchmark sanpier__catalogue-experiment-saner metric__rdkit-2026-3-3-wheel kernel__popwenman__casmi26-scorer-train-v80 \
  kernel__alexchilton__casmi26-scorer-train-v80 prvsiyan__casmi26-self-trained-scorer-seeds nakhun__casmi26-extlib2 qwertykeypadapple__casmi26-lotus-candidates \
  dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets dmitriigluzdov__casmi26-pubchem-popularity-prior; do
  ssh dlbox "test -d /var/tmp/casmi_base/in/$d" || { echo "skip $d (not on DL-BoxII)"; continue; }
  rsync -a --no-links dlbox:/var/tmp/casmi_base/in/$d/ $L/in/$d/; echo "$(date '+%m-%d %H:%M') $d $(du -sh $L/in/$d | cut -f1)"
done
echo MIRROR_DONE
