#!/bin/bash
# H-ALLNB: send every finished download to DL-BoxII and unpack it inside the box (tools/dbox.sh unzip). Runs until the download container is gone.
Z=/home/yuma/kg/casmi/work/census/zip; B=/var/tmp/casmi_base; L=/home/yuma/kg/casmi/work/census/push.log
while true; do
  alive=$(docker ps --format '{{.Names}}' | grep -c '^casmi-census-fetch$')
  for d in "$Z"/*/; do n=$(basename "$d"); [ -f "$d/OK" ] && [ ! -f "$d/SENT" ] || continue
    rsync -a --exclude OK --exclude SENT "$d" "dlbox:$B/zip/$n/" || continue
    ssh dlbox "cd ~/casmi && bash tools/dbox.sh unzip $n > /dev/null 2>&1; rc=\$?; rm -rf $B/zip/$n; ls $B/in/$n 2>/dev/null | wc -l; du -sm $B/in/$n | cut -f1; exit \$rc" < /dev/null > /tmp/push_$$ 2>&1; rc=$?
    echo "$(date '+%H:%M') $n rc=$rc $(tr '\n' ' ' < /tmp/push_$$)" >> "$L"; [ $rc = 0 ] && touch "$d/SENT"
  done
  [ "$alive" = 0 ] && break; sleep 20
done; echo "$(date '+%H:%M') end" >> "$L"
