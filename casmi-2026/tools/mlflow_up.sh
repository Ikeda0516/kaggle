#!/bin/bash
# 11-30 (user: 「MLflowを確認できるようにしてください。」): the MLflow page, always up on this machine only.
#   tools/mlflow_up.sh up | down | status
# http://localhost:5000 (Linux, Windows, and Cursor's PORTS tab from another machine). Loopback only: the page has no password. The container
# 12-04: MLflow 3.18's job runner (huey consumers) used up the 256 pids ("can't start new thread", the page did not load): it is off
# (the page does not need it) and the limit is 1024. The container
# is alone on its own network (no other container reaches it), sees only the MLflow directory (no keys, no repository, no GPU), runs as the user, and Docker restarts it (unless-stopped).
set -u; M=/home/yuma/kg/casmi/work/mlflow; N=casmi-mlflow
case "${1-}" in
  up) mkdir -p "$M"; docker rm -f $N > /dev/null 2>&1
    docker network inspect $N-net > /dev/null 2>&1 || docker network create $N-net > /dev/null || exit 1
    docker run -d --name $N --restart unless-stopped --runtime runc --network $N-net -p 127.0.0.1:5000:5000 -v "$M:$M" --user "$(id -u):$(id -g)" \
      --cap-drop ALL --security-opt no-new-privileges --read-only --tmpfs /tmp:size=512m --memory 2g --cpus 2 --pids-limit 1024 \
      --log-opt max-size=5m --log-opt max-file=2 -e HOME=/tmp -e TZ=Asia/Tokyo -e MLFLOW_DISABLE_TELEMETRY=true -e DO_NOT_TRACK=true \
      -e PYTHONDONTWRITEBYTECODE=1 -e MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false -e MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS=false -w /tmp casmi:cu128 mlflow server --host 0.0.0.0 --port 5000 --workers 1 \
      --backend-store-uri "sqlite:///$M/mlflow.db" --default-artifact-root "file://$M/artifacts" > /dev/null || exit 1
    for i in $(seq 1 40); do sleep 2; curl -s -o /dev/null -m 3 http://127.0.0.1:5000/health && { echo "up: http://localhost:5000"; exit 0; }; done
    echo "not answering after 80 s"; docker logs --tail 15 $N; exit 1 ;;
  down) docker rm -f $N ;;
  status) docker ps -a --filter name=^$N\$ --format '{{.Names}} {{.Status}} {{.Ports}}'; curl -s -m 5 -o /dev/null -w 'page: HTTP %{http_code}\n' http://127.0.0.1:5000/ ;;
  *) echo "usage: mlflow_up.sh up | down | status"; exit 2 ;;
esac
