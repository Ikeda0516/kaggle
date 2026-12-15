#!/bin/bash
# 11-29 (PLAN.md H-DLRT): start the resident container casmi-dlrt on DL-BoxII (tools/dlrt.py; image docker/dlrt/Dockerfile).
#   dlrt_up.sh print     show the docker command | build | up | down | status
# No sudo, no --privileged, no Docker socket, no SSH keys, no root: user 1008, the host's venv of NTL read-only. This Docker has no GPU runtime,
# so the GPU devices and the driver's libraries are passed one by one. --pid=host: tools/gside.sh compares its process tree with nvidia-smi's pids.
set -u; H=/home/yuma; L=/usr/lib/x86_64-linux-gnu; N=casmi-dlrt; IMG=casmi-dlrt:1
A=(--name $N --restart unless-stopped --pull=never --init --pid=host --user 1008:1008 --security-opt no-new-privileges --memory 90g --memory-swap 90g --shm-size 8g --stop-timeout 60)
V=$(cat /sys/module/nvidia/version 2>/dev/null); MISS=
for d in /dev/nvidia0 /dev/nvidia1 /dev/nvidia2 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do [ -e $d ] || MISS="$MISS $d"; A+=(--device $d); done
ro() { [ -e "$1" ] || MISS="$MISS $1"; A+=(--mount "type=bind,source=$1,target=$2,readonly"); }
for f in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-gpucomp.so.$V libnvidia-nvvm.so.4; do ro "$(readlink -f $L/$f)" /opt/nv/$f; done
ro /usr/bin/nvidia-smi /usr/bin/nvidia-smi; ro $H/ntl/.venv $H/ntl/.venv; ro $H/.local/share/uv $H/.local/share/uv; ro $H/kaggle_venv $H/kaggle_venv; ro $H/.kaggle $H/.kaggle; ro /etc/localtime /etc/localtime
for d in $H/casmi $H/kg/casmi /var/tmp/casmi_base; do [ -d $d ] || MISS="$MISS $d"; A+=(--mount "type=bind,source=$d,target=$d"); done
A+=(-e HOME=$H -e USER=yuma -e LOGNAME=yuma -e XDG_CACHE_HOME=/tmp/.cache -e TZ=Asia/Tokyo -e LD_LIBRARY_PATH=/opt/nv -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e DLRT_WAIT=${DLRT_WAIT:-900} -w $H/casmi)
running() { [ "$(docker inspect -f '{{.State.Running}}' $N 2>/dev/null)" = true ]; }
up() { [ -z "$MISS" ] || { echo "$(date '+%m-%d %H:%M') not started, missing:$MISS"; return 1; }
  docker image inspect $IMG > /dev/null || return 1
  docker inspect $N > /dev/null 2>&1 && { docker stop -t 60 $N > /dev/null; docker rm $N > /dev/null; }
  docker run -d "${A[@]}" $IMG python tools/dlrt.py; }
case "${1:-}" in
print) echo docker run -d "${A[@]}" $IMG python tools/dlrt.py;;
build) cd "$(dirname "$0")/../docker/dlrt" && docker build -q -t $IMG .;;
up) up;;
ensure) [ -f $H/casmi/jobq/DLRT_STOP ] && exit 0; running || { echo "$(date '+%m-%d %H:%M') casmi-dlrt is down: starting"; up; };;   # called by the autopilot of cron every 5 min
down) docker stop -t 60 $N && docker rm $N;;
status) docker ps --filter name=^$N\$ --format '{{.Names}} {{.Status}}'; cat $H/casmi/logs/dlrt_status.json; echo; docker logs --tail 5 $N 2>&1;;
*) echo "usage: dlrt_up.sh print|build|up|ensure|down|status"; exit 2;;
esac
