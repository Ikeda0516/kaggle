#!/bin/bash
# H-TOOLING (11-29): the DL-BoxII lanes at a glance, read only (make tmux-status, make dlbox-logs G=0).
#   tmux_status.sh            sessions, running jobs, GPUs, queue, the autopilot's last pass and alert
#   tmux_status.sh logs N     the end of the newest log of lane N (0-2)
S="ssh -n -o BatchMode=yes -o ConnectTimeout=15 dlbox"
case "${1:-}" in
"") $S 'cd ~/casmi || exit 1
  for s in casmi_g0 casmi_g1 casmi_g2 casmi_gs0 casmi_gs1 casmi_gs2; do tmux has-session -t "=$s" 2>/dev/null && echo "up    $s" || echo "DOWN  $s"; done
  echo "-- running"; for d in jobq/running_dlbox_g? jobq/gside_running_dlbox_g?; do echo "${d#jobq/}: $(ls -1 "$d" 2>/dev/null | tr "\n" " ")"; done
  echo "-- waiting: $(ls jobq/pending 2>/dev/null | wc -l) main, $(ls jobq/gside 2>/dev/null | wc -l) side"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
  df -h /home / | tail -2; echo "-- autopilot last pass: $(cat logs/autopilot_last 2>/dev/null)"; [ -s logs/AUTO_ALERT ] && { echo "-- ALERT"; tail -5 logs/AUTO_ALERT; }; true';;
logs) [[ "${2:-}" =~ ^[0-2]$ ]] || { echo "usage: tmux_status.sh logs 0|1|2"; exit 2; }
  $S "cd ~/casmi && j=\$(ls -1 jobq/running_dlbox_g$2 2>/dev/null | head -1); echo \"lane $2: \${j:-idle}\"; [ -n \"\$j\" ] && tail -n 25 \"logs/jobs/\${j%.sh}.log\"";;
*) echo "usage: tmux_status.sh [logs N]"; exit 2;;
esac
