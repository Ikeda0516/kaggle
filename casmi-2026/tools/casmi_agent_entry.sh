#!/bin/bash
# 11-17: one unattended Claude Code run inside the keyless container (tools/dock.sh agent; started on the host by tools/casmi_agent_launch.sh).
# No Kaggle or ssh key here; the repo is read-only except exp/ideas. The token is the setup-token file mounted read-only at /run/oauth_token;
# the config directory is a separate one, so the run cannot touch the sessions' memory or settings. The guard hook
# (tools/hooks/casmi_guard.py) also denies Kaggle writes, submissions, credentials, sudo and other users' data.
# Transcript, stderr and exit code: exp/ideas/run_out/<id>.{jsonl,err,rc}.   usage: casmi_agent_entry.sh PROMPT_FILE RUN_ID TIMEOUT_S
P=$1; ID=$2; TO=$3; R=/mnt/c/Users/xlq/large/kg/casmi; O=$R/exp/ideas/run_out
cd $R || exit 0
mkdir -p $O; J=$O/$ID.jsonl; E=$O/$ID.err; RC=$O/$ID.rc
export CLAUDE_CONFIG_DIR=/home/yuma/.claude_agent
grep -q "^sk-ant-oat" /run/oauth_token 2>/dev/null && export CLAUDE_CODE_OAUTH_TOKEN="$(tr -d '[:space:]' < /run/oauth_token)"
CL=$(ls -d /home/yuma/.nvm/versions/node/*/bin/claude 2>/dev/null | tail -1)
[ -x "$CL" ] || { echo "no claude CLI" >> "$E"; echo 127 > "$RC"; exit 0; }
# 11-17 (review): no file of the run can grow past 100 MB (hard limit, the run cannot raise it), the transcript and stderr are cut at
# 50 MB / 1 MB; tools/casmi_agent_launch.sh also stops the container when exp/ideas passes 500 MB
ulimit -Hf 102400; ulimit -Sf 102400
timeout "$TO" "$CL" -p "$(cat "$P")" --settings $R/tools/hooks/casmi_guard_settings.json --permission-mode bypassPermissions \
  --max-turns ${AGENT_TURNS:-200} --output-format stream-json --verbose 2> >(head -c 1000000 >> "$E") | head -c 50000000 >> "$J"
echo ${PIPESTATUS[0]} > "$RC"
exit 0
