#!/bin/bash
# 11-16: download the input datasets of the public 0.492 lineage (kernel-metadata.json of casmi26-l4-lam035) as zip files, WITHOUT unpacking
# (untrusted archives: they are opened only in a keyless, network-less box). Small ones first. Run: tools/dock.sh run bash exp/2026-11-16/dl_base.sh
# -> /home/yuma/kg/casmi/ext/kaggle/zip/<owner>__<slug>/ ; log logs/dl_base.log. Re-running skips what is complete (marker .done).
Z=/home/yuma/kg/casmi/ext/kaggle/zip; K=/home/yuma/ntl_venv/bin/kaggle; mkdir -p $Z
for d in metric/rdkit-2026-3-3-wheel sanpier/catalogue-experiment-saner samartalwar/casmi-2026-spectral-library-massbankharmonized \
         sanpier/casmi-spectrum-model-v1 dmitriigluzdov/casmi26-natural-product-knowledge-table dmitriigluzdov/casmi26-natural-product-panel-benchmark \
         takumuhata/casmi26-extlib dmitriigluzdov/casmi26-fold-safe-fpnet dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets \
         dmitriigluzdov/casmi26-pubchem-popularity-prior; do
  o=$Z/${d/\//__}; mkdir -p $o
  [ -f $o/.done ] && continue
  echo "$(date '+%m-%d %H:%M:%S') start $d"
  if $K datasets download -d $d -p $o > $o/.log 2>&1; then touch $o/.done; echo "$(date '+%m-%d %H:%M:%S') done $d $(du -sh $o | cut -f1)"
  else echo "$(date '+%m-%d %H:%M:%S') FAILED $d: $(tail -c 300 $o/.log | tr '\n' ' ')"; fi
done
o=$Z/kernel__popwenman__casmi26-scorer-train-v80; mkdir -p $o
[ -f $o/.done ] || { $K kernels output popwenman/casmi26-scorer-train-v80 -p $o > $o/.log 2>&1 && touch $o/.done; echo "$(date '+%m-%d %H:%M:%S') kernel output rc=$? $(du -sh $o | cut -f1)"; }
echo "$(date '+%m-%d %H:%M:%S') all done"
