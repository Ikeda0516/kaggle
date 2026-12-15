#!/bin/bash
# 11-27 user: 「C: の空きを大幅に確保するために、casmiようのコンペのssh接続先のディレクトリ /large/GROUP/aaa/mm にファイルを移動してもいいです。」
# Each item -> one tar on mdx-cpu:/large/GROUP/aaa/mm/archive/w1127/<neutral name>.tar (no competition names in paths there).
# The sha256 of the tar stream is computed here and on mdx; the local copy is removed ONLY when both match and tar exited 0.
# Log: logs/cleanup_1127_move_mdx.txt. (16:20 fix: the list is read on fd 3; ssh inside the loop had eaten stdin after item 1.) Restore: ssh mdx-cpu 'cat .../NAME.tar' | tar xf - -C /home/yuma/kg/casmi/PARENT
set -uo pipefail
K=/home/yuma/kg/casmi; RD=/large/GROUP/aaa/mm/archive/w1127; LOG=/mnt/c/Users/xlq/large/kg/casmi/logs/cleanup_1127_move_mdx.txt
ssh -n mdx-cpu "mkdir -p $RD" || exit 1
while read -r name parent item <&3; do
  [ -z "$name" ] && continue; [ -e "$K/$parent/$item" ] || { echo "$(date '+%m-%d %H:%M') skip (absent) $parent/$item" >> $LOG; continue; }
  sz=$(du -sh "$K/$parent/$item" | cut -f1); t0=$(date +%s)
  SF=$(mktemp); tar cf - -C "$K/$parent" "$item" | tee >(sha256sum | cut -d' ' -f1 > $SF) | ssh mdx-cpu "cat > $RD/$name.tar"; rc=$?
  for i in $(seq 60); do [ -s $SF ] && break; sleep 1; done; lsha=$(cat $SF); rm -f $SF
  rsha=$(ssh -n mdx-cpu "sha256sum $RD/$name.tar" | cut -d' ' -f1)
  if [ $rc -eq 0 ] && [ -n "$lsha" ] && [ "$lsha" = "$rsha" ]; then
    rm -rf "$K/$parent/$item"; echo "$(date '+%m-%d %H:%M') MOVED $parent/$item ($sz, $(( $(date +%s) - t0 )) s) -> mdx-cpu:$RD/$name.tar sha256 $lsha" >> $LOG
  else
    echo "$(date '+%m-%d %H:%M') KEPT (mismatch or error rc=$rc) $parent/$item local $lsha remote $rsha" >> $LOG
  fi
done 3<<'LIST'
np67 . np67
pt . pubchem_tier
wnp2b . work_np2b
ext_ms ext msgpt
ext_z ext zenodo_21346580
ext_dw ext dreams_w
base_in casmi_base in
LIST
echo "$(date '+%m-%d %H:%M') DONE" >> $LOG
