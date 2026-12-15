#!/bin/bash
# 11-16 13:00: the rest of exp/2026-11-16/dl_base.sh (the PubChem prior resumes from its partial file; fold-safe-fpnet again; the scorer kernel's
# output), with a guard: the ext4 disk is a vhdx on C: (35 GB free), so the download stops when C: has less than 25 GB left.
# The zips go on to DL-BoxII (/var/tmp/casmi_base/zip) from the host and are removed here. Run: tools/dock.sh run bash exp/2026-11-16/dl_base2.sh
Z=/home/yuma/kg/casmi/ext/kaggle/zip; K=/home/yuma/ntl_venv/bin/kaggle; C=/mnt/c/Users/xlq/large/kg/casmi
guard() { while sleep 20; do a=$(df -BG --output=avail $C | tail -1 | tr -dc 0-9); if [ "${a:-0}" -lt 25 ]; then echo "$(date '+%m-%d %H:%M:%S') GUARD: C: has ${a} GB left, stopping"; echo "$(date '+%m-%d %H:%M') dl_base2: stopped, C: has ${a} GB left" >> $C/logs/ALERT; pkill -f "[k]aggle datasets download"; pkill -f "[k]aggle kernels output"; touch $Z/.guard_stop; exit; fi; done; }
guard & G=$!
for d in dmitriigluzdov/casmi26-fold-safe-fpnet dmitriigluzdov/casmi26-pubchem-popularity-prior; do
  o=$Z/${d/\//__}; mkdir -p $o
  [ -f $o/.done ] || [ -f $Z/.guard_stop ] && continue
  echo "$(date '+%m-%d %H:%M:%S') start $d"
  if $K datasets download -d $d -p $o > $o/.log 2>&1; then touch $o/.done; echo "$(date '+%m-%d %H:%M:%S') done $d $(du -sh $o | cut -f1)"
  else echo "$(date '+%m-%d %H:%M:%S') FAILED $d: $(tail -c 300 $o/.log | tr '\n' ' ')"; fi
done
o=$Z/kernel__popwenman__casmi26-scorer-train-v80; mkdir -p $o
[ -f $o/.done ] || [ -f $Z/.guard_stop ] || { $K kernels output popwenman/casmi26-scorer-train-v80 -p $o > $o/.log 2>&1 && touch $o/.done; echo "$(date '+%m-%d %H:%M:%S') kernel output $(du -sh $o | cut -f1) $(tail -c 200 $o/.log | tr '\n' ' ')"; }
kill $G 2>/dev/null; echo "$(date '+%m-%d %H:%M:%S') all done"
