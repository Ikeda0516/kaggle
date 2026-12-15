#!/bin/bash
# 11-18 (user: 「GPUが1つ空いています。常にGPUを使うよう監視する仕組みを整えて、無駄ではない本質な実験を常に行うようにしてください。」)
# The session's periodic check (a session cron every 30 min runs this): the GPUs, the runway, and the runs that ended since the last check,
# with their judgment lines. The session then judges them against PLAN.md and queues the next registered experiments (no seed-only runs).
# Reads only; the one write is logs/gpu_watch.last (the time of this check).
cd /mnt/c/Users/xlq/large/kg/casmi || exit 1
last=$(cat logs/gpu_watch.last 2>/dev/null || echo "00-00 00:00"); now=$(date '+%m-%d %H:%M')
echo "=== gpu_watch $now (previous check $last) ==="
python3 - <<'EOF'
import json
try: s = json.load(open("logs/gpu_state.json"))
except Exception as e: print("gpu_state.json unreadable:", e); raise SystemExit
print("state at", s["at"], "| gpus", " ".join(f"{g}={u}%/{m}MiB" for g, u, m in s["gpus"]))
print("IDLE (min):", s["idle_min"] or "none", "| pending", s["pending"], "| runway (unfed items)", s["runway"])
EOF
echo "--- ALERT since the previous check"; awk -v t="$last" '$1" "$2 > t' logs/ALERT 2>/dev/null | tail -8
echo "--- runs that ended since the previous check"
{ grep -h " END " logs/worker*.log 2>/dev/null; timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=8 dlbox 'grep -h " END " ~/casmi/logs/worker.log' 2>/dev/null; } |
  awk -v t="$last" '$1" "$2 > t' | sort | while read -r d h m g _ job rc; do
    echo "$d $h $m $g $job $rc"; j=${job%.sh}
    f=logs/jobs/$j.log; [ -f "$f" ] || f=logs/jobs_dlbox/$j.log
    [ -f "$f" ] && grep -hE "^H-|H-[A-Za-z0-9]+:|FLARE_TRAINED|Error|error" "$f" | tail -4 | cut -c1-260 | sed 's/^/    /'
  done
echo "--- queued (unfed) in jobq/backlog.tsv"; python3 -c "
import sys; sys.path.insert(0,'tools'); import casmi_feed as F
b,_=F.parse_backlog(open('jobq/backlog.tsv').read()); fed=F.fed_names(open('jobq/fed.tsv').read())
print(' '.join(f'{n}({m})' for n,m,_ in b if n not in fed) or 'NOTHING')"
echo "$now" > logs/gpu_watch.last
