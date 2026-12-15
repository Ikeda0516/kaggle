#!/bin/bash
# 11-18 (user: 「trust cvで https://www.kaggle.com/code/heliosli/casmi26-0-495-public-demo に負けていないか確認してください。」):
# the input datasets of the 0.495 notebook that the box does not have yet, ONE AT A TIME as zip files (untrusted: unpacked only in the box),
# each sent to DL-BoxII /var/tmp/casmi_base/zip/<owner>__<slug>/ by the host and removed here at once (C: holds the ext4 vhdx; 3.5 GB free).
# Guard: stops when C: has less than 1500 MB. Part 1 (container): tools/dock.sh run bash exp/2026-11-18/dl_495.sh get <owner/slug>
# Part 2 (host): bash exp/2026-11-18/dl_495.sh all   (loops: get in the container, rsync, remove)
Z=/home/yuma/kg/casmi/ext/kaggle/zip; C=/mnt/c/Users/xlq/large/kg/casmi
if [ "$1" = get ]; then
  d=$2; o=$Z/${d/\//__}; mkdir -p $o
  /home/yuma/ntl_venv/bin/kaggle datasets download -d $d -p $o > $o/.log 2>&1 && touch $o/.done; exit 0
fi
for d in heliosli/casmi26-analyticon-megx heliosli/casmi26-joint-ranker heliosli/casmi26-pxv2-deploy heliosli/casmi26-rt-np heliosli/casmi26-m5-v2d heliosli/casmi26-rr-v3 heliosli/casmi26-frigid-e1; do
  n=${d/\//__}; o=$Z/$n
  if ssh -o ConnectTimeout=15 dlbox "test -f /var/tmp/casmi_base/zip/$n/.done" < /dev/null; then echo "skip $d"; continue; fi
  a=$(df -BM --output=avail /mnt/c | tail -1 | tr -dc 0-9); [ "${a:-0}" -lt 1500 ] && { echo "GUARD: C: ${a} MB"; exit 1; }
  echo "$(date '+%m-%d %H:%M:%S') get $d"
  ( cd $C && tools/dock.sh run bash exp/2026-11-18/dl_495.sh get $d ) &
  P=$!; while kill -0 $P 2>/dev/null; do a=$(df -BM --output=avail /mnt/c | tail -1 | tr -dc 0-9); if [ "${a:-0}" -lt 1500 ]; then pkill -f "[k]aggle datasets download"; echo "GUARD: C: ${a} MB, stopped"; rm -rf $o; exit 1; fi; sleep 5; done
  [ -f $o/.done ] || { echo "FAILED $d: $(tail -c 300 $o/.log)"; rm -rf $o; continue; }
  rsync -a --timeout=600 -e "ssh -o ConnectTimeout=15" $o/ dlbox:/var/tmp/casmi_base/zip/$n/ < /dev/null && echo "$(date '+%m-%d %H:%M:%S') sent $d $(du -sh $o | cut -f1)" && rm -rf $o
done
echo "$(date '+%m-%d %H:%M:%S') all done"
