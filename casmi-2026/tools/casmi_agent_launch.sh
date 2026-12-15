#!/bin/bash
# 11-17: host side of CASMI's unattended idea run. casmi-runtime has no docker, so tools/casmi_ideas.sh (inside it) writes a request
# logs/agent_req/<id>.json and this starts the keyless container (tools/dock.sh agent casmi-agent-<id> tools/casmi_agent_entry.sh ...),
# detached. Called every 2 min on the host by NTL's tools/local_ensure.sh. One run at a time; a bad request is refused (logged, left as
# logs/agent_req/started/<id>.failed). 11-17 (review): exp/ideas emptied before a start, a disk watchdog while the run lasts. Tests: tests/test_casmi_agent_launch.py (CAL_DRY=1 prints the command, CAL_ROOT).
# 11-27: CAL_PS_OUT (tests) stands in for the docker listing; only idea-run containers (casmi-agent-<8 digits>_<4 digits>) count as busy,
# not the always-up relay casmi-agent-proxy (it matched '^casmi-agent-' and blocked every run 11-17..11-27).
# 11-27 (review): the listing's exit status is kept (a failed docker ps counts as busy, not as 0 runs); the hook works only with CAL_DRY;
# one tick at a time (flock on logs/agent_req/.lock); a request older than its timeout + 1800 s is refused (casmi_ideas.sh already gated
# that slot as ended, so its report would never be collected); a run busy past 11400 s raises one ALERT.
# 11-27 H-AUTOLAB (review fix): when the container is gone the watchdog writes logs/agent_req/started/<id>.gone (outside exp/ideas, which the
# run can write); tools/casmi_ideas.sh gates a run's code only after that, so nothing in exp/ideas can change while it is read.
D_ps() { if [ -n "$CAL_DRY" ] && [ -n "${CAL_PS_OUT+x}" ]; then [ -n "$CAL_PS_FAIL" ] && return 1; printf '%s\n' "$CAL_PS_OUT"; return 0; fi; if id -nG | grep -qw docker; then docker ps --format '{{.Names}}'; else sg docker -c "docker ps --format '{{.Names}}'"; fi 2>/dev/null; }
main() {
R=${CAL_ROOT:-/mnt/c/Users/xlq/large/kg/casmi}; cd $R || exit 0; Q=logs/agent_req; ST=$Q/started; mkdir -p $Q $ST; K=${CAL_K:-/home/yuma/kg/casmi}
exec 9> $Q/.lock; flock -n 9 || exit 0
for f in $Q/*.json; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  if [ -z "$CAL_DRY" ] || [ -n "${CAL_PS_OUT+x}" ]; then
    ps_out=$(D_ps) || break
    busy=$(printf '%s\n' "$ps_out" | grep -E '^casmi-agent-[0-9]{8}_[0-9]{4}$' | head -1)
    if [ -n "$busy" ]; then s=$ST/${busy#casmi-agent-}.started
      if [ -f "$s" ] && [ $(( $(date +%s) - $(stat -c %Y "$s") )) -gt 11400 ] && [ ! -f "$s.alerted" ]; then touch "$s.alerted"
        echo "$(date '+%m-%d %H:%M') casmi idea run $busy still up past 11400 s: it blocks later runs (docker kill it if hung)" >> logs/ALERT; fi
      break; fi
  fi
  # 11-27 review fix: a new run empties exp/ideas, so it waits until every earlier run has been gated (its outputs copied)
  ug=""; for q in logs/ideas/*.requested; do [ -f "$q" ] || continue; qi=$(basename "$q" .requested); [ "$qi.json" = "$(basename "$f")" ] && continue
    [ -f logs/ideas/$qi.gated ] || { ug=$qi; break; }; done
  [ -n "$ug" ] && [ -z "$CAL_DRY" ] && { echo "$(date '+%m-%d %H:%M:%S') waiting: $ug is not gated yet" >> logs/agent_launch.log; break; }
  b=$(basename "$f"); mv "$f" $ST/$b 2>/dev/null || continue; age=$(( $(date +%s) - $(stat -c %Y "$ST/$b") ))
  read -r id pf to < <(python3 - "$ST/$b" <<'PYEOF'
import json, re, sys
try:
    r = json.load(open(sys.argv[1])); to = int(r["timeout"]); i = str(r["id"]); p = str(r["prompt"])
    ok = re.fullmatch(r"[0-9]{8}_[0-9]{4}", i) and p == f"logs/ideas/{i}.prompt" and 600 <= to <= 10800
    print(i, p, to) if ok else print("BAD")
except Exception:
    print("BAD")
PYEOF
)
  if [ "$id" = BAD ] || [ -z "$to" ] || [ ! -f "$pf" ] || [ -L "$pf" ]; then echo "$(date '+%m-%d %H:%M:%S') refused $b" >> logs/agent_launch.log
    [[ "${b%.json}" =~ ^[0-9]{8}_[0-9]{4}$ ]] && echo 125 > "$ST/${b%.json}.failed"; continue; fi
  if [ $age -gt $(( to + 1800 )) ]; then echo "$(date '+%m-%d %H:%M:%S') refused $b: stale (${age} s old, slot already gated)" >> logs/agent_launch.log
    echo 124 > "$ST/$id.failed"; continue; fi
  # 11-17 (review): the config directory is a tmpfs inside the container now (no host files to clean, nothing follows a link here).
  # Everything an earlier run left in exp/ideas is removed (its outputs were copied by tools/casmi_ideas.sh before this request was
  # written): no planted CLAUDE.md, report or link survives into the next run, and the directory does not grow.
  [ -z "$CAL_DRY" ] && find exp/ideas -mindepth 1 -delete 2>> logs/agent_launch.log
  cmd=(bash tools/dock.sh agent casmi-agent-$id bash tools/casmi_agent_entry.sh "$pf" "$id" "$to")
  # 11-17: the internal network and its proxy first; if they cannot be made, the run does not start (fail closed)
  if [ -z "$CAL_DRY" ] && ! bash tools/agent_net.sh >> logs/agent_launch.log 2>&1; then
    echo "$(date '+%m-%d %H:%M:%S') network/proxy not ready; $id not started" >> logs/agent_launch.log; echo 125 > $ST/$id.failed; continue; fi
  if [ -n "$CAL_DRY" ]; then echo "${cmd[@]}"; continue; fi
  if "${cmd[@]}" >> logs/agent_launch.log 2>&1 9>&-; then echo "$(date '+%m-%d %H:%M:%S') started $id" >> logs/agent_launch.log; touch $ST/$id.started
    # 11-17 (review): a watchdog while the container runs: exp/ideas over 500 MB -> the container is stopped and the directory emptied
    setsid nohup bash -c 'while docker ps --format "{{.Names}}" 2>/dev/null | grep -qx "casmi-agent-$0" || sg docker -c "docker ps --format {{.Names}}" 2>/dev/null | grep -qx "casmi-agent-$0"; do
        if [ "$(du -sm --one-file-system exp/ideas 2>/dev/null | cut -f1)" -gt 500 ] || [ "$(find exp/ideas -xdev 2>/dev/null | head -n 20001 | wc -l)" -gt 20000 ]; then
          { docker kill "casmi-agent-$0" || sg docker -c "docker kill casmi-agent-$0"; } > /dev/null 2>&1; find exp/ideas -mindepth 1 -delete 2>/dev/null
          echo "$(date "+%m-%d %H:%M") casmi idea run $0 stopped: exp/ideas passed 500 MB or 20000 entries (emptied)" >> logs/ALERT; break; fi
        sleep 5; done
      # 11-27 review fix: .gone only when docker positively says the container no longer exists (a failing docker ps is not proof)
      for i in $(seq 120); do o=$( { docker inspect "casmi-agent-$0" || sg docker -c "docker inspect casmi-agent-$0"; } 2>&1 >/dev/null )
        case "${o,,}" in *"no such object"*|*"no such container"*) touch "logs/agent_req/started/$0.gone"; exit 0;; esac; sleep 30; done
      echo "$(date "+%m-%d %H:%M") casmi idea run $0: could not confirm the container is gone (no .gone; the 6 h fallback gates it)" >> logs/ALERT' "$id" > /dev/null 2>&1 < /dev/null 9>&- &
  else echo 125 > $ST/$id.failed; echo "$(date '+%m-%d %H:%M:%S') docker run failed for $id" >> logs/agent_launch.log; fi
  break
done
}
main "$@"; exit 0
