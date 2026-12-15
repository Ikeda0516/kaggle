#!/bin/bash
# The main process of the always-on container casmi-runtime (tools/dock.sh runtime; restarted by Docker and by NTL's tools/local_ensure.sh
# on the host every 2 min). Every 2 min: the /pub windows (tools/pub_12h.sh), the local GPU worker (tools/worker.sh local 0, one copy by
# flock), the feeder of the 4 GPUs (tools/casmi_feed.py),
# 11-17: the judge of finished runs (tools/autojudge.py). 12-04: the hourly MLflow sync (tools/mlflow_hourly.sh). Heartbeat: logs/runtime.alive. Stop the whole loop: logs/RUNTIME_STOP.
# 11-16: the body is a function called on the last line, and edits replace the file (new inode): a running copy never reads a half-edited file
main() {
cd /mnt/c/Users/xlq/large/kg/casmi; mkdir -p logs
while true; do
  [ -f logs/RUNTIME_STOP ] && { sleep 120; continue; }
  touch logs/runtime.alive
  bash tools/pub_12h.sh > /dev/null 2>&1
  setsid nohup bash tools/worker.sh local 0 > /dev/null 2>&1 < /dev/null &
  timeout 900 python3 tools/casmi_feed.py >> logs/feed.log 2>&1
  # 11-17 (user: 「これからも継続的にGPUに仕事を足すようにしてください」): judge finished runs of jobq/judge.tsv (oof/autojudge.tsv); one copy (flock)
  setsid nohup timeout 7200 python3 tools/autojudge.py >> logs/autojudge.log 2>&1 < /dev/null &
  # 12-04 (user: 「MLFlowで実験管理できていますか。」→「お願いいたします。」): results into MLflow at most hourly; one copy (flock); log logs/mlflow_hourly.log
  setsid nohup timeout 4500 bash tools/mlflow_hourly.sh > /dev/null 2>&1 < /dev/null &
  sleep 120
done
}
main "$@"; exit
