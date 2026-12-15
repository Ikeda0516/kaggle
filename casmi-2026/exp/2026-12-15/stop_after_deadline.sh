#!/bin/bash
# 12-14 23:2x: put logs/pub_runs/STOP in this repository at 12-15 09:00:30 JST (the deadline is 08:59), so that no /pub window runs after it.
cd "$(dirname "$0")/../.." || exit 1
t=$(TZ=Asia/Tokyo date -d '2026-12-15 09:00:30' +%s)
while [ "$(date +%s)" -lt "$t" ]; do sleep 20; done
mkdir -p logs/pub_runs && touch logs/pub_runs/STOP && echo "$(date '+%m-%d %H:%M:%S') STOP placed" >> logs/stop_after_deadline.log
