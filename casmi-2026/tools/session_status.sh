#!/bin/bash
# CASMI session start status (11-16; to be called by a SessionStart hook that the user adds to .claude/settings.local.json). Fast: no Kaggle call.
cd /mnt/c/Users/xlq/large/kg/casmi 2>/dev/null || exit 0
age() { [ -e "$1" ] && echo "$(( ($(date +%s) - $(stat -c %Y "$1")) / 60 )) min ago" || echo never; }
echo "=== CASMI session status $(date '+%m-%d %H:%M') JST (tools/session_status.sh) | deadline 2026-12-14 23:59 UTC ==="
echo "casmi-runtime heartbeat: $(age logs/runtime.alive) (must be < 3 min; tools/dock.sh runtime)"
echo "local GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | head -1) | jobq local: pending $(ls jobq/pending 2>/dev/null | grep -c '\.sh$') running $(ls jobq/running 2>/dev/null | grep -c '\.sh$') failed $(ls jobq/failed 2>/dev/null | grep -c '\.sh$')"
echo "DL-BoxII: $(timeout 15 ssh -o ConnectTimeout=8 -o BatchMode=yes dlbox 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr "\n" ";"; echo " | pending $(ls ~/casmi/jobq/pending | grep -c "\.sh$") running $(ls ~/casmi/jobq/running | grep -c "\.sh$") failed $(ls ~/casmi/jobq/failed | grep -c "\.sh$") | /home free $(df -h /home | tail -1 | awk "{print \$4}")"' 2>/dev/null || echo unreachable)"
echo "backlog: $(grep -cv '^#' jobq/backlog.tsv 2>/dev/null) lines, fed $( [ -f jobq/fed.tsv ] && wc -l < jobq/fed.tsv || echo 0) | last feed: $(tail -1 logs/feed.log 2>/dev/null)"
echo "/pub: $(grep -h 'my best Public' logs/pub_12h.log 2>/dev/null | tail -1) | last SUBMITTED: $(grep -h SUBMITTED logs/pub_12h.log 2>/dev/null | tail -1)"
[ -s logs/ALERT ] && echo "ALERT: $(tail -3 logs/ALERT | tr '\n' ' ')"
echo "last EXP: $(grep '^| EXP-' EXP_SUMMARY.md 2>/dev/null | tail -1 | cut -c1-160)"
echo "recent results: $(ls -t /home/yuma/kg/casmi/work/fp/*/result.json 2>/dev/null | head -4 | xargs -r -n1 dirname | xargs -r -n1 basename | tr '\n' ' ')"
bash "$(dirname "$0")/guard.sh" 2>/dev/null
