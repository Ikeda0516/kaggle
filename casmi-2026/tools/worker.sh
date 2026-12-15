#!/bin/bash
# CASMI GPU worker (11-16, user: 「casmiにおいてGPUを無駄なく使えるようにしてください。」). One per GPU:
#   local  : inside the container casmi-runtime (tools/casmi_runtime.sh): tools/worker.sh local 0
#   DL-BoxII: tmux casmi_g<G> (started by tools/casmi_feed.py): tools/worker.sh dlbox <G>
# Takes jobq/pending/*.sh in name order (a number prefix = priority) when its GPU is free, and runs it with CUDA_VISIBLE_DEVICES=<G> and
# PY = the machine's Python (local: the image's python; DL-BoxII: NTL's venv + ~/casmi/pylib for RDKit 2026.3.3).
# "Free" (11-16 review: a job loads its arrays for tens of seconds before it touches the GPU, so one low reading is not enough):
#   less than WORKER_FREE_MB (2000) MiB in use on two readings WORKER_RECHECK_S (10) s apart, and the lock /tmp/gpu_<machine>_g<G>.lock
#   free; the lock is held for the whole job (NTL's local worker takes the same lock for its jobs on the local GPU).
# Header lines of a job:
#   # machine: local|dlbox   only that machine     # gpu: N   only that GPU     # needs: PATH ...   wait until those exist
#   # timeout: SECONDS       default WORKER_JOB_TIMEOUT (43200 = 12 h)
# Only regular files named <plain>.sh are jobs. Each worker has its own jobq/running_<machine>_g<G>/; what is left there when it starts
# (a restart or a reboot killed the job) goes back to pending/. Logs: logs/jobs/<job>.log; the job ends in jobq/done or jobq/failed.
# Stop: jobq/STOP (all), jobq/STOP_<machine>_g<G> (one). New code between jobs: touch jobq/RESTART_<machine>_g<G>.
# Tests: tests/test_worker_sh.py (WORKER_SMI = a command printing the used MiB, WORKER_ONCE = one pass).
# 11-16: the body is a function called on the last line, and edits replace the file (new inode): a running copy never reads a half-edited file
main() {
M=$1; G=${2:-0}
cd "$(dirname "$0")/.." || exit 1
RUN=jobq/running_${M}_g$G
mkdir -p jobq/pending $RUN jobq/done jobq/failed logs/jobs
exec 9>/tmp/casmi_worker_${M}_g$G${WORKER_LOCKTAG:-}.lock; flock -n 9 || exit 0
if [ "$M" = dlbox ]; then export PY=${PY:-$HOME/ntl/.venv/bin/python} PYTHONPATH=$HOME/casmi/pylib${PYTHONPATH:+:$PYTHONPATH}
else export PY=${PY:-python3}; fi
export CASMI_MACHINE=$M CUDA_DEVICE_ORDER=PCI_BUS_ID
GL=/tmp/gpu_${M}_g$G${WORKER_LOCKTAG:-}.lock
log() { echo "$(date '+%m-%d %H:%M:%S') [$M g$G] $*" >> logs/worker.log; }
used() { if [ -n "$WORKER_SMI" ]; then $WORKER_SMI; else nvidia-smi --id=$G --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; fi; }
# 11-27 H-AUTOLAB (review fix): the GPU memory of a tools/gside.sh side job (jobq/gside_mem_<M>_g<G>, fresh within 120 s) does not count
side_mb() { local f=jobq/gside_mem_${M}_g$G s; [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 120 ] || { echo 0; return; }; s=$(head -c 12 "$f" | tr -dc 0-9); echo ${s:-0}; }
free() { local u; u=$(used); [[ "$u" =~ ^[0-9]+$ ]] || { smi_bad; return 1; }; u=$(( u - $(side_mb) )); [ "$u" -lt ${WORKER_FREE_MB:-2000} ]; }
# 11-27 review fix: a pending job of ours that could run here (machine, gpu, needs)
elig() { local j p jm jg n; for j in $(ls jobq/pending 2>/dev/null | sort); do p=jobq/pending/$j; [[ "$j" =~ ^[A-Za-z0-9_.-]+\.sh$ ]] && [ -f "$p" ] && [ ! -L "$p" ] || continue
  jm=$(sed -n 's/^# machine: *//p' "$p" | head -1); [ -n "$jm" ] && [ "$jm" != "$M" ] && continue
  jg=$(sed -n 's/^# gpu: *//p' "$p" | head -1); [ -n "$jg" ] && [ "$jg" != "$G" ] && continue
  for n in $(sed -n 's/^# needs: *//p' "$p"); do [ -e "$n" ] || continue 2; done; return 0; done; return 1; }
smi_bad() { [ -f logs/smi_alert_${M}_g$G ] && return; echo "$(date '+%m-%d %H:%M') worker $M g$G: nvidia-smi gives no reading; no job can start" >> logs/ALERT; touch logs/smi_alert_${M}_g$G; }
for j in $RUN/*.sh; do [ -f "$j" ] && mv "$j" jobq/pending/ && log "requeued $(basename $j)"; done
log "start"
while true; do
  [ -f jobq/STOP ] || [ -f jobq/STOP_${M}_g$G ] && { log "STOP"; exit 0; }
  [ -f jobq/RESTART_${M}_g$G ] && { rm -f jobq/RESTART_${M}_g$G; log "RESTART"; exec 9>&-; exec bash tools/worker.sh "$M" "$G"; }
  ran=0
  # 11-27 review fix: a side job (tools/gside.sh) holds memory and one of our jobs waits on a tight GPU -> ask it to yield (it is requeued)
  YF=jobq/gside_yield_${M}_g$G
  if [ "$(side_mb)" -gt 0 ] && elig; then u0=$(used); if [[ "$u0" =~ ^[0-9]+$ ]] && [ "$u0" -gt ${WORKER_YIELD_USED_MB:-26000} ]; then
    { [ -f $YF ] && [ $(( $(date +%s) - $(stat -c %Y $YF) )) -lt 600 ]; } || log "asked the side job to yield ($u0 MiB in use)"; touch $YF; fi; fi
  if free && sleep ${WORKER_RECHECK_S:-10} && free; then
    exec 7>$GL
    if flock -n 7; then
      for j in $(ls jobq/pending 2>/dev/null | sort); do
        p=jobq/pending/$j
        [[ "$j" =~ ^[A-Za-z0-9_.-]+\.sh$ ]] && [ -f "$p" ] && [ ! -L "$p" ] || continue
        jm=$(sed -n 's/^# machine: *//p' "$p" | head -1); [ -n "$jm" ] && [ "$jm" != "$M" ] && continue
        jg=$(sed -n 's/^# gpu: *//p' "$p" | head -1); [ -n "$jg" ] && [ "$jg" != "$G" ] && continue
        ok=1; for n in $(sed -n 's/^# needs: *//p' "$p"); do [ -e "$n" ] || ok=0; done; [ $ok = 1 ] || continue
        to=$(sed -n 's/^# timeout: *\([0-9][0-9]*\).*/\1/p' "$p" | head -1); to=${to:-${WORKER_JOB_TIMEOUT:-43200}}
        mv "$p" $RUN/$j 2>/dev/null || continue           # the claim (mv is atomic: two workers never take one job)
        rm -f $YF; log "START $j (timeout $to s)"; CUDA_VISIBLE_DEVICES=$G timeout --kill-after=60 $to bash $RUN/$j > logs/jobs/${j%.sh}.log 2>&1 9>&- 7>&-; rc=$?
        if [ $rc = 0 ]; then mv $RUN/$j jobq/done/; else mv $RUN/$j jobq/failed/; fi
        log "END $j rc=$rc$([ $rc = 124 ] && echo ' (time limit)')"; ran=1; break
      done
    fi
    exec 7>&-
  fi
  [ -n "$WORKER_ONCE" ] && exit 0
  [ $ran = 1 ] || sleep ${WORKER_SLEEP:-15}
done
}
main "$@"; exit
