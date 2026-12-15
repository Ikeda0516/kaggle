#!/bin/bash
# 11-24 user: move finished intermediate dirs from DL-BoxII (/home 97% full) to the lab server's /large/GROUP/aaa/mm/archive.
# The lab server has no route to DL-BoxII or the internet: relay through this machine. Verify by file count + bytes + md5 list, then delete on DL-BoxII.
set -euo pipefail
ST=/home/yuma/kg/casmi/stage_offload; R=/large/GROUP/aaa/mm/archive/dlbox_work
mkdir -p $ST; ssh mdx-cpu "mkdir -p $R"
for d in "$@"; do
  rsync -a --no-links dlbox:kg/casmi/$d/ $ST/$d/
  rsync -a --no-links $ST/$d/ mdx-cpu:$R/$d/
  a=$(ssh dlbox "cd ~/kg/casmi/$d && find . -type f -print0 | sort -z | xargs -0 md5sum | md5sum")
  b=$(ssh mdx-cpu "cd $R/$d && find . -type f -print0 | sort -z | xargs -0 md5sum | md5sum")
  [ "$a" = "$b" ] || { echo "MISMATCH $d" >&2; exit 1; }
  ssh dlbox "du -sh ~/kg/casmi/$d; find ~/kg/casmi/$d -type f" > logs/cleanup_$(date +%m%d)_dlbox_$d.txt
  ssh dlbox "rm -rf ~/kg/casmi/$d"; rm -rf $ST/$d
  echo "moved $d -> mdx-cpu:$R/$d (md5 list identical)"
done
ssh dlbox 'df -h /home | tail -1'; ssh mdx-cpu "du -sh $R"
