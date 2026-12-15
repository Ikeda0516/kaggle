#!/bin/bash
# CASMI: run project commands inside Docker (11-16; the same rule as NTL: all local execution in containers, no symlinks).
# Image casmi:cu128 = ntl:cu128 + RDKit 2026.3.3 (the metric's version) and the mass-spec packages (docker/casmi/Dockerfile).
# Host places: the repo (this directory) and /home/yuma/kg/casmi (ext4: data/, hf/ = HF_HOME, work/), mounted at the same paths.
#   tools/dock.sh build                 # (re)build the image
#   tools/dock.sh run CMD ...           # one-off container with the GPU, cwd = repo, removed at exit
#   tools/dock.sh run --name N CMD ...  # same, with a container name
#   tools/dock.sh shell                 # interactive bash
set -e
R=/mnt/c/Users/xlq/large/kg/casmi; K=/home/yuma/kg/casmi; IMG=${CASMI_IMG:-casmi:cu128}
D() { if [ -n "$DOCK_DRY" ]; then printf '%s\n' docker "$@"; return 0; fi; if id -nG | grep -qw docker; then docker "$@"; else local t; t=$(mktemp /tmp/dock.XXXXXX); printf '%q ' docker "$@" > $t; sg docker -c "bash $t"; local rc=$?; rm -f $t; return $rc; fi; }
# 12-15 23:45 (user 12-15 21:14: 「casmiコンペでGPUを二度と使わないでください。」): no container gets a GPU (the GPU flag is gone; tests/test_dock_nogpu.py)
case "$1" in
  build) cd $R/docker/casmi && D build -t casmi:cu128 . ;;
  run|shell)
    mode=$1; shift; name=()
    [ "$1" = "--name" ] && { name=(--name "$2"); shift 2; }
    mkdir -p $K/data $K/hf $K/work
    M=(-v $R:$R -v $K:$K -v /tmp:/tmp -v /home/yuma/.kaggle:/home/yuma/.kaggle)
    E=(-e HF_HOME=$K/hf -e HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} -e OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} -e TZ=Asia/Tokyo -e PYTHONDONTWRITEBYTECODE=1)
    lim=(); [ -n "$DOCK_MEM" ] && lim=(--memory "$DOCK_MEM" --memory-swap "$DOCK_MEM")   # e.g. DOCK_MEM=29g to emulate a Kaggle box
    port=(); [[ "$DOCK_PORT" =~ ^[1-9][0-9]{3,4}$ ]] && port=(-p "127.0.0.1:$DOCK_PORT:$DOCK_PORT")   # 11-29 H-TOOLING: make mlflow-ui (loopback only)
    if [ $mode = shell ]; then D run --rm -it --ipc=host "${M[@]}" "${E[@]}" -w $R $IMG bash
    else D run --rm --ipc=host "${lim[@]}" "${port[@]}" "${name[@]}" "${M[@]}" "${E[@]}" -w $R $IMG "$@"; fi ;;
  agent)   # 11-17: the KEYLESS container of the unattended idea run (tools/casmi_agent_launch.sh -> tools/casmi_agent_entry.sh; user 11-17:
    # 「codeやdiscussionを分析したり…外部のサイトで…口コミから有益な情報をえるなどして、常にGPUが空かないようにしてください。」).
    #   - no ~/.kaggle, ~/.ssh, no GPU, no host /tmp, no /home/yuma/kg/casmi (data and weights);
    #   - the repo is READ-ONLY except exp/ideas (its reports and proposals; tools/idea_gate.py reads them as untrusted data);
    #   - the Claude CLI (read-only) and the setup-token file read-only (as NTL's agent runs);
    #   - 11-17 (review): its config directory is a tmpfs (nothing an injected run writes there survives the run or reaches the host), and
    #     the guard hook is also the managed settings file (/etc/claude-code/managed-settings.json, read-only), which the run cannot turn off.
    #   tools/dock.sh agent NAME CMD ...   (detached, removed at exit; DOCK_DRY=1 prints the docker command)
    shift; name=$1; shift
    [[ "$name" =~ ^casmi-agent-[0-9]{8}_[0-9]{4}$ ]] || { echo "bad agent name"; exit 2; }
    mkdir -p $R/exp/ideas
    A=(-v $R:$R:ro -v $R/exp/ideas:$R/exp/ideas -v /home/yuma/.nvm:/home/yuma/.nvm:ro
       --mount type=tmpfs,destination=/home/yuma/.claude_agent,tmpfs-size=536870912,tmpfs-mode=0700
       -v $R/tools/hooks/casmi_guard_settings.json:/etc/claude-code/managed-settings.json:ro
       --mount type=tmpfs,destination=$R/oof,tmpfs-size=8388608,tmpfs-mode=0755)
    # 11-27 H-AUTOLAB (review fix): oof/ holds per-molecule CV results (where each eval answer sits); the run sees an empty oof/ with only
    # the automatic judgements of the own-model runs (autojudge.tsv, aggregates) mounted back read-only
    [ -f $R/oof/autojudge.tsv ] && A+=(-v $R/oof/autojudge.tsv:$R/oof/autojudge.tsv:ro)
    [ -f /home/yuma/.claude/ntl_oauth_token ] && A+=(-v /home/yuma/.claude/ntl_oauth_token:/run/oauth_token:ro)
    E=(-e TZ=Asia/Tokyo -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e NVIDIA_VISIBLE_DEVICES=void -e HOME=/home/yuma)
    # 11-17 (user: 「お願いします。」): no route to the LAN, the host or DL-BoxII. The container is only on the internal network
    # casmi-agent-net; the web goes through the proxy casmi-agent-proxy (tools/agent_net.sh, tools/proxy/squid.conf), which refuses
    # private / loopback / link-local ranges and DL-BoxII's organisation block. Without the network the start fails (fail closed).
    P=http://casmi-agent-proxy:3128
    E+=(-e HTTPS_PROXY=$P -e HTTP_PROXY=$P -e https_proxy=$P -e http_proxy=$P -e NO_PROXY= -e no_proxy=)
    D run -d --rm --init --network casmi-agent-net --pids-limit 1024 --cpus ${AGENT_CPUS:-4} --memory ${AGENT_MEM:-12g} --security-opt no-new-privileges \
      --name "$name" "${A[@]}" "${E[@]}" -w $R $IMG "$@" ;;
  runtime)   # 11-16: the always-on container casmi-runtime (tools/casmi_runtime.sh: /pub twice a day, the local GPU worker, the feeder of the
    # 4 GPUs). Kept alive by Docker (--restart unless-stopped) and by NTL's tools/local_ensure.sh on the host (every 2 min).
    # 12-15 21:15 (user: 「casmiコンペでGPUを二度と使わないでください。」): never (re)start it while logs/RUNTIME_STOP exists
    [ -f $R/logs/RUNTIME_STOP ] && exit 0
    st=$(D inspect -f '{{.State.Running}}' casmi-runtime 2>/dev/null || true)
    [ "$st" = "true" ] && exit 0
    [ -n "$st" ] && D rm -f casmi-runtime > /dev/null
    mkdir -p $K/data $K/hf $K/work
    D run -d --init --restart unless-stopped --ipc=host --name casmi-runtime -v $R:$R -v $K:$K -v /tmp:/tmp \
      -v /home/yuma/.kaggle:/home/yuma/.kaggle:ro -v /home/yuma/.ssh:/home/yuma/.ssh:ro \
      -e HF_HOME=$K/hf -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=8 -e TZ=Asia/Tokyo -e PYTHONDONTWRITEBYTECODE=1 -w $R $IMG bash tools/casmi_runtime.sh ;;
  *) echo "usage: tools/dock.sh build | run [--name N] CMD ... | shell | runtime"; exit 2 ;;
esac
