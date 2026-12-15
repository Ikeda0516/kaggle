#!/bin/bash
# CASMI guardrails that a machine can check (AGENTS.md; 11-16). Prints one WARN line per broken rule, nothing when all is well.
#   C: free >= 25 GB (the local ext4 is a vhdx on C:) | DL-BoxII: / free >= 150 GB, /home >= 30 GB, load <= 45 | jobq failures | ALERT file
a=$(df -BG --output=avail /mnt/c 2>/dev/null | tail -1 | tr -dc 0-9); [ "${a:-99}" -lt 25 ] && echo "WARN C: has ${a} GB left (AGENTS.md 3: the local ext4 is a vhdx on C:)"
r=$(ssh -o ConnectTimeout=10 -o BatchMode=yes dlbox 'echo $(df -BG --output=avail / | tail -1 | tr -dc 0-9) $(df -BG --output=avail /home | tail -1 | tr -dc 0-9) $(cut -d" " -f1 /proc/loadavg | cut -d. -f1) $(ls ~/casmi/jobq/failed 2>/dev/null | wc -l)' 2>/dev/null < /dev/null)
if [ -n "$r" ]; then set -- $r
  [ "$1" -lt 150 ] && echo "WARN DL-BoxII / has $1 GB left (floor 150)"; [ "$2" -lt 30 ] && echo "WARN DL-BoxII /home has $2 GB left (floor 30)"
  [ "$3" -gt 45 ] && echo "WARN DL-BoxII load $3 on 36 cores (AGENTS.md 3: one heavy CPU job at a time)"; [ "$4" -gt 0 ] && echo "WARN DL-BoxII has $4 failed job(s) in jobq/failed"
else echo "WARN DL-BoxII unreachable"; fi
cd "$(dirname "$0")/.." && n=$(ls jobq/failed 2>/dev/null | wc -l) && [ "$n" -gt 0 ] && echo "WARN $n failed local job(s) in jobq/failed"
[ -f jobq/STOP_local_g0 ] && echo "WARN jobq/STOP_local_g0 exists (the local worker is paused)"; exit 0
