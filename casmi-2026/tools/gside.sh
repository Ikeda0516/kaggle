#!/bin/bash
# 11-27 H-AUTOLAB (user 11-27: 「GPUを積極的に使ってほしいです。常駐コンテナで、GPUを常に使い続けるような仕組みを整える」): a SECOND job
# stream per GPU, next to tools/worker.sh. The worker's jobs are often CPU-bound for hours (chain notebooks, the scorer kit's
# preprocessing) and leave the GPU at 0 %; this one starts a GPU-heavy job from jobq/gside/ (name order) whenever the GPU is really idle:
#   - utilisation <= GSIDE_UTIL_MAX (25) % on GSIDE_READS (3) readings GSIDE_GAP_S (20) s apart;
#   - free GPU memory >= the job's need ("# gpu-mem-gb: N" header, default 16, at most 20) + GSIDE_MARGIN_MB (6000);
#   - the worker's own job (if any) has run for GSIDE_SETTLE_S (900) s, so it is past its loading phase;
#   - MemAvailable of the machine >= GSIDE_MIN_RAM_GB (32) (DL-BoxII is shared).
# While a side job runs, a watchdog reads its GPU memory every GSIDE_WATCH_S (30) s (nvidia-smi compute apps of its process tree) and
# writes it to jobq/gside_mem_<M>_g<G> (tools/worker.sh subtracts it); above the declared need + 2048 MiB the whole tree is killed (review
# fix 11-27: the need is declared by untrusted specs). One side job per GPU (flock on jobq/.gside_lock_<M>_g<G>, kept by the job itself,
# so an orphaned job blocks a second runner). Headers as the worker: # machine, # gpu, # needs, # timeout (default 32400).
# Logs logs/jobs_gside/<job>.log; the job ends in jobq/gside_done or jobq/gside_failed (not counted by the feeder's circuit breaker).
#   gside.sh dlbox G   (tmux casmi_gs<G>, kept up by tools/casmi_feed.py)
# Stop: jobq/STOP (all), jobq/GSIDE_STOP. Restart with new code between jobs: touch jobq/RESTART_GSIDE_<M>_g<G>.
# 11-27 review fixes: jobs left in running/ by a dead runner go to gside_failed (never re-run untrusted code by accident); the watchdog
# snapshots the process tree once for both signals, fails closed after 3 unreadable per-process readings, and also caps the tree's RSS
# (GSIDE_RSS_GB 48: DL-BoxII is shared); the worker asks for the GPU back with jobq/gside_yield_<M>_g<G> (fresh < 600 s) when GPU
# memory is tight -> the side job is killed and requeued, and no side job starts while the request is fresh; a job waiting > 24 h is logged
# once as ALERT.
# Tests: tests/test_gside.py (GSIDE_SMI "util, free_mib", GSIDE_APPS "pid, used_mib" lines, GSIDE_MEMINFO, GSIDE_ONCE = one pass).
main() {
M=$1; G=${2:-0}; cd "$(dirname "$0")/.." || exit 1
[[ "$M" =~ ^(dlbox|local)$ ]] && [[ "$G" =~ ^[0-2]$ ]] || { echo "usage: gside.sh dlbox|local G" >&2; exit 2; }
Q=jobq/gside; RUN=jobq/gside_running_${M}_g$G; MEMF=jobq/gside_mem_${M}_g$G; mkdir -p $Q $RUN jobq/gside_done jobq/gside_failed logs/jobs_gside
exec 9>jobq/.gside_lock_${M}_g$G; flock -n 9 || exit 0
if [ "$M" = dlbox ]; then export PY=${PY:-$HOME/ntl/.venv/bin/python} PYTHONPATH=$HOME/casmi/pylib${PYTHONPATH:+:$PYTHONPATH}; else export PY=${PY:-python3}; fi
export CASMI_MACHINE=$M CUDA_DEVICE_ORDER=PCI_BUS_ID
log() { echo "$(date '+%m-%d %H:%M:%S') [$M g$G] $*" >> logs/gside.log; }
smi() { if [ -n "${GSIDE_SMI-}" ]; then $GSIDE_SMI; else timeout 20 nvidia-smi --id=$G --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; fi; }
apps() { if [ -n "${GSIDE_APPS-}" ]; then $GSIDE_APPS; else timeout 20 nvidia-smi --id=$G --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null; fi; }
ram_gb() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' "${GSIDE_MEMINFO:-/proc/meminfo}"; }
# prints the smallest free MiB over the readings if the GPU stayed idle on every reading, else nothing
idle_free() { local i r u f min=""; for i in $(seq ${GSIDE_READS:-3}); do r=$(smi | tr -d ' '); u=${r%%,*}; f=${r##*,}
    [[ "$u" =~ ^[0-9]+$ ]] && [[ "$f" =~ ^[0-9]+$ ]] || return 1; [ "$u" -le ${GSIDE_UTIL_MAX:-25} ] || return 1
    { [ -z "$min" ] || [ "$f" -lt "$min" ]; } && min=$f; [ $i -lt ${GSIDE_READS:-3} ] && sleep ${GSIDE_GAP_S:-20}; done; echo "$min"; }
settled() { local j now; now=$(date +%s); for j in jobq/running_${M}_g$G/*.sh; do [ -f "$j" ] || continue
    [ $(( now - $(stat -c %Z "$j") )) -ge ${GSIDE_SETTLE_S:-900} ] || return 1; done; return 0; }
tree() { ps -e -o pid=,ppid= | awk -v r="$1" '{p[$1]=$2} END {s[r]=1; do {c=0; for (k in p) if (!(k in s) && (p[k] in s)) {s[k]=1; c=1}} while (c); for (k in s) print k}'; }
# GPU MiB of the given pids (one line "MIB UNKNOWN": UNKNOWN 1 when a listed pid has no numeric reading)
job_mib() { local t=" $* "; apps | tr -d ' ' | awk -F, -v t="$t" 'index(t, " " $1 " ") {if ($2 ~ /^[0-9]+$/) s += $2; else u = 1} END {print s + 0, u + 0}'; }
job_rss_gb() { [ $# -gt 0 ] || { echo 0; return; }; ps -o rss= -p "$(echo "$@" | tr ' ' ',')" 2>/dev/null | awk '{s += $1} END {print int(s / 1048576)}'; }
YF=jobq/gside_yield_${M}_g$G; yield_on() { [ -f $YF ] && [ $(( $(date +%s) - $(stat -c %Y $YF) )) -lt 600 ]; }
killtree() { local p=$(tree "$1" | tr '\n' ' '); kill -TERM $p 2>/dev/null; sleep ${GSIDE_KILL_WAIT_S:-20}; kill -KILL $p 2>/dev/null; }
for j in $RUN/*.sh; do [ -f "$j" ] && mv "$j" jobq/gside_failed/ && log "left over from a dead runner: $(basename $j) -> gside_failed (not re-run)"; done
echo 0 > $MEMF; log "start"
while true; do
  [ -f jobq/STOP ] || [ -f jobq/GSIDE_STOP ] && { log "STOP"; exit 0; }
  [ -f jobq/RESTART_GSIDE_${M}_g$G ] && { rm -f jobq/RESTART_GSIDE_${M}_g$G; log "RESTART"; exec 9>&-; exec bash tools/gside.sh "$M" "$G"; }
  ran=0; have=0
  for j in $(ls $Q 2>/dev/null | sort); do [[ "$j" =~ ^[A-Za-z0-9_.-]+\.sh$ ]] && [ -f "$Q/$j" ] && [ ! -L "$Q/$j" ] && have=1 && break; done
  for j in $Q/*.sh; do [ -f "$j" ] && [ ! -f "$j.alerted" ] && [ $(( $(date +%s) - $(stat -c %Y "$j") )) -gt 86400 ] && touch "$j.alerted" && log "ALERT $(basename $j) has waited over 24 h (needs / RAM / GPU never free?)"; done
  if [ $have = 1 ] && ! yield_on && settled && [ "$(ram_gb)" -ge ${GSIDE_MIN_RAM_GB:-32} ] && fm=$(idle_free) && [ -n "$fm" ]; then
    for j in $(ls $Q 2>/dev/null | sort); do
      p=$Q/$j; [[ "$j" =~ ^[A-Za-z0-9_.-]+\.sh$ ]] && [ -f "$p" ] && [ ! -L "$p" ] || continue
      [ -n "${CASMI_IN_CONTAINER-}" ] && [[ "$j" != *_ranklab.sh ]] && continue   # 11-29 H-DLRT: the standby container can run only these
      jm=$(sed -n 's/^# machine: *//p' "$p" | head -1); [ -n "$jm" ] && [ "$jm" != "$M" ] && continue
      jg=$(sed -n 's/^# gpu: *//p' "$p" | head -1); [ -n "$jg" ] && [ "$jg" != "$G" ] && continue
      ok=1; for n in $(sed -n 's/^# needs: *//p' "$p"); do [ -e "$n" ] || ok=0; done; [ $ok = 1 ] || continue
      gb=$(sed -n 's/^# gpu-mem-gb: *\([0-9][0-9]*\).*/\1/p' "$p" | head -1); gb=${gb:-16}; [ "$gb" -le 20 ] || gb=20
      [ "$fm" -ge $(( gb * 1024 + ${GSIDE_MARGIN_MB:-6000} )) ] || continue
      to=$(sed -n 's/^# timeout: *\([0-9][0-9]*\).*/\1/p' "$p" | head -1); to=${to:-32400}
      mv "$p" $RUN/$j 2>/dev/null || continue
      log "START $j (free $fm MiB, needs $gb GB, timeout $to s)"; cap=$(( gb * 1024 + 2048 ))
      CUDA_VISIBLE_DEVICES=$G timeout --kill-after=60 $to bash $RUN/$j > logs/jobs_gside/${j%.sh}.log 2>&1 &
      jp=$!; over=0; unk=0; yielded=0
      while kill -0 $jp 2>/dev/null; do
        ps_=$(tree $jp | tr '\n' ' '); read -r u uk <<< "$(job_mib $ps_)"; echo "$u" > $MEMF; r=$(job_rss_gb $ps_)
        [ "$uk" = 1 ] && unk=$((unk + 1)) || unk=0
        if [ "$u" -gt $cap ] || [ $unk -ge 3 ] || [ "$r" -gt ${GSIDE_RSS_GB:-48} ]; then over=1
          log "KILL $j: GPU $u MiB (cap $cap, unreadable x$unk), RSS $r GB"; killtree $jp; break; fi
        if yield_on; then yielded=1; log "YIELD $j: the worker needs the GPU"; killtree $jp; break; fi
        sleep ${GSIDE_WATCH_S:-30}
      done
      wait $jp; rc=$?; echo 0 > $MEMF; [ $over = 1 ] && rc=137
      if [ $yielded = 1 ]; then mv $RUN/$j $Q/; log "requeued $j after yielding"; ran=1; break; fi
      if [ $rc = 0 ]; then mv $RUN/$j jobq/gside_done/; else mv $RUN/$j jobq/gside_failed/; fi
      log "END $j rc=$rc$([ $rc = 124 ] && echo ' (time limit)')$([ $over = 1 ] && echo ' (killed: GPU memory / RSS / unreadable)')"; ran=1; break
    done
  fi
  [ -n "${GSIDE_ONCE-}" ] && exit 0
  [ $ran = 1 ] || sleep ${GSIDE_SLEEP:-60}
done
}
main "$@"; exit
