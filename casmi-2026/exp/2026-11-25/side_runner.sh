#!/bin/bash
# 11-25 (user: 「4つのGPUを持てあますことなく使い続けてください」): a SECOND job stream on one DL-BoxII GPU, next to the worker's job, for
# GPU-light chain lanes that leave the A6000 at 0 % most of the time. Queue ~/casmi/jobq/side_g<G>.tsv (name<TAB>command, '#' comments),
# done names -> side_g<G>.done, logs -> logs/jobs_side/<name>.log. Stop: touch ~/casmi/jobq/STOP or jobq/SIDE_STOP.
# usage (tmux on DL-BoxII): bash exp/2026-11-25/side_runner.sh G
G=$1; cd ~/casmi || exit 1; mkdir -p logs/jobs_side; Q=jobq/side_g$G.tsv; DN=jobq/side_g$G.done; touch $Q $DN
export CUDA_VISIBLE_DEVICES=$G PY=$HOME/ntl/.venv/bin/python PYTHONPATH=$HOME/casmi/pylib
while true; do
  [ -e jobq/STOP ] || [ -e jobq/SIDE_STOP ] && exit 0
  line=$(grep -v '^#' $Q | while IFS=$'\t' read -r n c; do [ -n "$n" ] && ! grep -qxF "$n" $DN && { printf '%s\t%s\n' "$n" "$c"; break; }; done)
  [ -z "$line" ] && { sleep 120; continue; }
  n=${line%%$'\t'*}; c=${line#*$'\t'}
  ( echo "$(date '+%m-%d %H:%M') START $n gpu $G"; bash -c "$c"; echo "$(date '+%m-%d %H:%M') END $n rc=$?" ) > logs/jobs_side/$n.log 2>&1
  echo "$n" >> $DN
done
