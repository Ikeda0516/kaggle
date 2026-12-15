#!/bin/bash
# 11-24: run public-notebook lanes on THIS machine's A5000 (tools/lbox.sh via BASE_RUNNER) from the queue jobq/local_lanes.tsv
# (name <TAB> command, run from the repo root; '#' comments). Each job waits for and holds the local GPU lock that tools/worker.sh uses
# (/tmp/gpu_local_g0.lock), so it never overlaps the runtime's local jobs. Done names -> jobq/local_lanes.done; logs logs/local_lanes/.
cd /mnt/c/Users/xlq/large/kg/casmi || exit 1; mkdir -p logs/local_lanes; touch jobq/local_lanes.done; echo $$ > jobq/local_lanes.pid
export DBOX_BASE=/home/yuma/kg/casmi/casmi_base BASE_RUNNER=lbox.sh CASMI_REPO=/mnt/c/Users/xlq/large/kg/casmi CUDA_VISIBLE_DEVICES=0 PY="bash tools/dock.sh run python"
while true; do
  [ -e jobq/STOP ] && exit 0
  line=$(grep -v '^#' jobq/local_lanes.tsv 2>/dev/null | while IFS=$'\t' read -r n c; do [ -n "$n" ] && ! grep -qxF "$n" jobq/local_lanes.done && { printf '%s\t%s\n' "$n" "$c"; break; }; done)
  [ -z "$line" ] && { sleep 300; continue; }
  n=${line%%$'\t'*}; c=${line#*$'\t'}
  ( flock 7; echo "$(date '+%m-%d %H:%M') START $n"; bash -c "$c"; echo "$(date '+%m-%d %H:%M') END $n rc=$?" ) 7>/tmp/gpu_local_g0.lock > logs/local_lanes/$n.log 2>&1
  echo "$n" >> jobq/local_lanes.done
done
