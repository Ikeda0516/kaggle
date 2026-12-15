#!/bin/bash
# CASMI /pub every 2 hours (12-04; twice a day from 11-16, user: 「何としてでも、casmi版のコマンドpubを行えるように実装してください。」「Code タブのスコアを使う方式にして
# ください。」; the same rhythm as NTL's exp/2026-11-11/pub_12h.sh). Called every 2 min by tools/casmi_runtime.sh (container casmi-runtime).
# Windows (JST): 12-04 (user: 2 hours instead of 12, 「お願いいたします。」) twelve 2-hour windows from 09:10 (w00 09:10-11:09 ... w11
# 07:10-08:59; 09:00-09:09 none; the UTC day's slots come back at 09:00 JST): a tie on the board goes to the earlier submission, so a better
# public notebook is followed within about 2 hours. Until 12-04: am 09:10-21:09, pm 21:10-08:59. Stop: logs/pub_runs/STOP.
cd /mnt/c/Users/xlq/large/kg/casmi; mkdir -p logs/pub_runs
[ -f logs/pub_runs/STOP ] && exit 0
exec 9>/tmp/casmi_pub12h.lock; flock -n 9 || exit 0
hm=${PUB_NOW_HM:-$(date +%H%M)}; m=$(( 10#${hm:0:2} * 60 + 10#${hm:2:2} ))
if [ $m -ge 550 ]; then day=$(date +%Y%m%d); off=$(( m - 550 ))
elif [ $m -lt 540 ]; then day=$(date -d yesterday +%Y%m%d); off=$(( m + 1440 - 550 ))
else exit 0; fi
key=$(printf '%s_w%02d' "$day" $(( off / 120 )))
[ -f logs/pub_runs/$key ] && exit 0
L=logs/pub_12h.log; echo "######## $(date '+%m-%d %H:%M:%S') /pub ($key)" >> $L
# 11-28 (review): tell the DL-BoxII autopilot (tools/dlbox_autopilot.py) that this PC runs /pub now, so the two never overlap
timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 dlbox 'touch ~/casmi/jobq/.local_alive' 2>/dev/null
timeout 1500 python3 tools/autosub.py --submit --top 40 2>&1 | grep -v Warning >> $L; rc=${PIPESTATUS[0]}
echo "######## $(date '+%m-%d %H:%M:%S') end rc=$rc" >> $L
# 11-16 (review): a failed run (rc 1 listing, 2 a candidate's error) is retried at most 3 times in the window, then the window is closed
# with an ALERT (no 60 scrapes in 2 h)
if [ "$rc" = 0 ]; then date '+%m-%d %H:%M:%S' > logs/pub_runs/$key
else n=$(( $(cat logs/pub_runs/$key.tries 2>/dev/null || echo 0) + 1 )); echo $n > logs/pub_runs/$key.tries
  if [ $n -ge 3 ]; then echo "$(date '+%m-%d %H:%M:%S') FAILED x$n" > logs/pub_runs/$key
    # 12-04 (review): one ALERT line a UTC day, not one per window
    a=logs/pub_runs/alert_$(date -u +%Y%m%d)
    [ -f $a ] || { touch $a; echo "$(date '+%m-%d %H:%M') pub_12h: /pub failed 3 times in the window $key (logs/pub_12h.log; one ALERT a day)" >> logs/ALERT; }
  fi
fi
