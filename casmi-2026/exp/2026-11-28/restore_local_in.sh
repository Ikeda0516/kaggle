#!/bin/bash
# 11-28 (user 11-28「今まで、C:などの空きが不十分でできなかったことがあれば、空きを作って実行してください。」): bring back to the local
# box ($K/casmi_base/in) the inputs a 0.505 chain run needs (moved to mdx on 11-27 to protect C:), from DL-BoxII, so the local CPU can run
# chain jobs again. C: holds the WSL disk ext4.vhdx (not sparse); writes inside reuse the space freed on 11-27 only as long as the vhdx does
# not grow, so every copy is watched: stop when the vhdx grows by more than GROW_MB (8 GB) or C: has less than MIN_FREE_GB (12) free.
# usage: restore_local_in.sh DIR...     log: logs/restore_local_in.log
set -u; K=/home/yuma/kg/casmi/casmi_base/in; L=/mnt/c/Users/xlq/large/kg/casmi/logs/restore_local_in.log; GROW_MB=${GROW_MB:-8192}; MIN_FREE_GB=${MIN_FREE_GB:-12}
V='C:\Users\xlq\AppData\Local\wsl\{7cb76f35-8697-4167-bff6-37486b69c03e}\ext4.vhdx'
vsz() { powershell.exe -NoProfile -Command "(Get-Item '$V').Length" 2>/dev/null | tr -d '\r'; }
cfree() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$L"; }
V0=$(vsz); [[ "$V0" =~ ^[0-9]+$ ]] || { log "cannot read the vhdx size: stop"; exit 2; }; log "start vhdx $V0 C: free $(cfree) GB"
for d in "$@"; do
  [[ "$d" =~ ^[A-Za-z0-9_.-]+$ ]] || { log "bad name $d"; exit 2; }
  rsync -aL --partial "dlbox:/var/tmp/casmi_base/in/$d" "$K/" & p=$!
  while kill -0 $p 2>/dev/null; do
    sleep 15; v=$(vsz); f=$(cfree)
    if [[ "$v" =~ ^[0-9]+$ ]] && [ $(( (v - V0) / 1048576 )) -gt "$GROW_MB" ] || [ "${f:-0}" -lt "$MIN_FREE_GB" ]; then
      kill $p; wait $p 2>/dev/null; log "STOP during $d: vhdx grew $(( (v - V0) / 1048576 )) MB, C: free $f GB"; exit 3; fi
  done
  wait $p; rc=$?; log "$d rc=$rc size $(du -shL "$K/$d" | cut -f1) vhdx +$(( ($(vsz) - V0) / 1048576 )) MB C: free $(cfree) GB"; [ $rc = 0 ] || exit 4
done
log "DONE"
