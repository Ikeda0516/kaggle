#!/bin/bash
# The hourly sync of results into MLflow (12-04, user: 「MLFlowで実験管理できていますか。」→「お願いいたします。」).
# Called every 2 min by tools/casmi_runtime.sh; does the work at most once an hour (stamp), one copy at a time (flock):
#   1. the result.json of RankLab's runs from DL-BoxII (only those files)   2. my submissions and their scores (tools/fetch_subs.py)
#   3. the records waiting in oof/mlflow_pending (python -m casmi.track sync)   4. python -m casmi.track_import (ranklab, components,
#   allnb, submissions, exp = EXP_SUMMARY.md). Same steps as `make mlflow-sync`, without the extra container. Log: logs/mlflow_hourly.log.
# Stop: logs/MLFLOW_HOURLY_STOP. Tests: tests/test_track_more.py (stub commands on PATH, the env names below).
# The body is a function called on the last line, so a running copy never reads a half-edited file.
main() {
R=${CASMI_REPO:-/mnt/c/Users/xlq/large/kg/casmi}
cd "$R" || exit 1
STAMP=${MLFLOW_HOURLY_STAMP:-logs/mlflow_hourly.stamp}
LOG=${MLFLOW_HOURLY_LOG:-logs/mlflow_hourly.log}
LOCK=${MLFLOW_HOURLY_LOCK:-/tmp/casmi_mlflow_hourly.lock}
STOPF=${MLFLOW_HOURLY_STOPFILE:-logs/MLFLOW_HOURLY_STOP}
K=${MLFLOW_HOURLY_WORK:-/home/yuma/kg/casmi/work}
mkdir -p "$(dirname "$LOG")" && exec >> "$LOG" 2>&1 || exit 1
[ -f "$STOPF" ] && exit 0
exec 9>"$LOCK" || { echo "$(date '+%m-%d %H:%M:%S') cannot open the lock $LOCK"; exit 1; }
flock -n 9 || exit 0
# the stamp first: a step that keeps failing is tried once an hour, not every 2 min
if [ -f "$STAMP" ] && [ $(( $(date +%s) - $(stat -c %Y "$STAMP") )) -lt 3600 ]; then exit 0; fi
touch "$STAMP" || { echo "$(date '+%m-%d %H:%M:%S') cannot touch the stamp $STAMP"; exit 1; }
echo "#### $(date '+%m-%d %H:%M:%S') start"
mkdir -p "$K/ranklab_mirror"
# -rt --no-links: files only (no symlink from the remote side); no --delete: nothing local is removed
timeout 900 rsync -rt --no-links -e "ssh -o BatchMode=yes -o UpdateHostKeys=no -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4" \
  --prune-empty-dirs --include='*/' --include='result.json' --exclude='*' \
  dlbox:/var/tmp/casmi_base/ranklab/runs "$K/ranklab_mirror/" || echo "rsync rc=$?"
timeout 300 python3 tools/fetch_subs.py "$K/kaggle_subs.csv" || echo "fetch_subs rc=$?"
PYTHONPATH=src timeout 1200 python3 -m casmi.track sync || echo "track sync rc=$?"
PYTHONPATH=src timeout 1800 python3 -m casmi.track_import || echo "track_import rc=$?"
echo "#### $(date '+%m-%d %H:%M:%S') end"
}
main "$@"; exit
