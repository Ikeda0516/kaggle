#!/bin/bash
# The local GPU box (11-24, user: 「手元のGPUでも何か実験を行ってください」; E-22 MS-GPT). Untrusted code and pickled weights (torch .pt)
# run ONLY here on the local GPU: no network (--network none), read-only root, every capability dropped, no-new-privileges, user nobody
# (65534), limits on memory / processes / time, /tmp a tmpfs. Mounted: CODE (read-only) at /code, each ASSET dir (read-only) at /a/<n>,
# DEPS (read-only, a pip --target dir made by `gbox.sh deps`) on PYTHONPATH before the image's own user site (RDKit lives there), and an output directory OUT at /out (the only writable place).
# Nothing else of the host: no repository, no home, no ~/.kaggle, no ~/.ssh. Image casmi-gbox:1 (docker/gbox: casmi:cu128 + libxrender1).
#   tools/gbox.sh deps REQ_FILE DEPS_DIR      pip install --no-deps --target DEPS_DIR -r REQ_FILE (every dependency pinned in the list; network on, but NO untrusted code mounted;
#                                             REQ_FILE is copied in, it must be a plain list of name==version lines)
#   tools/gbox.sh run CODE DEPS OUT [ASSET...] -- CMD ...    (GBOX_GPU (0), GBOX_MEM (24g), GBOX_WALL seconds (14400))
# What a run leaves in OUT is untrusted data: read it as parquet / json / csv only. Tests: tests/test_gbox.py (GBOX_DRY=1).
set -e
IMG=${GBOX_IMG:-casmi-gbox:1}; K=/home/yuma/kg/casmi
D() { if [ -n "$GBOX_DRY" ]; then printf '%s\n' docker "$@"; return 0; fi; if id -nG | grep -qw docker; then docker "$@"; else local t; t=$(mktemp /tmp/gbox.XXXXXX); printf '%q ' docker "$@" > $t; sg docker -c "bash $t"; local rc=$?; rm -f $t; return $rc; fi; }
inside() { local p; p=$(realpath -m -- "$1"); [[ "$p" == $K/* ]] && [ -d "$p" ] && [ ! -L "$1" ] && echo "$p"; }
case "$1" in
  deps)
    REQ=$2; DEP=$(inside "$3") || { echo "gbox: DEPS_DIR must be an existing directory under $K" >&2; exit 2; }
    [ -f "$REQ" ] && ! grep -vqE '^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+$|^$' "$REQ" || { echo "gbox: REQ_FILE must hold name==version lines only" >&2; exit 2; }
    T=$(mktemp -d /tmp/gboxreq.XXXXXX); cp "$REQ" $T/req.txt; chmod -R a+rX $T
    D run --rm --cap-drop ALL --security-opt no-new-privileges --user 1000:1000 -e HOME=/tmp -v $T:/req:ro -v "$DEP":/deps \
      $IMG python -m pip install --no-cache-dir --no-deps --target /deps -r /req/req.txt
    rc=$?; rm -rf $T; exit $rc ;;
  run)
    CODE=$(inside "$2") && DEP=$(inside "$3") && OUT=$(inside "$4") || { echo "gbox: CODE, DEPS and OUT must be existing directories under $K" >&2; exit 2; }
    shift 4; M=(); n=0
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do
      a=$(inside "$1") || { echo "gbox: ASSET $1 must be an existing directory under $K" >&2; exit 2; }; M+=(-v "$a":/a/$n:ro); n=$((n+1)); shift
    done
    [ "$1" = "--" ] && [ $# -gt 1 ] || { echo "usage: gbox.sh run CODE DEPS OUT [ASSET...] -- CMD ..." >&2; exit 2; }
    shift
    [[ "${GBOX_GPU:-0}" =~ ^[0-9]$ ]] || { echo "gbox: bad GBOX_GPU" >&2; exit 2; }
    D run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --user 65534:65534 --gpus "device=${GBOX_GPU:-0}" \
      --pids-limit 1024 --memory ${GBOX_MEM:-24g} --memory-swap ${GBOX_MEM:-24g} --shm-size 4g \
      --tmpfs /tmp:rw,size=8g,exec,nosuid,nodev -e HOME=/tmp -e PYTHONPATH=/deps:/code/src:/home/yuma/.local/lib/python3.13/site-packages -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -v "$CODE":/code:ro -v "$DEP":/deps:ro -v "$OUT":/out "${M[@]}" -w /code \
      $IMG timeout ${GBOX_WALL:-14400} "$@" ;;
  *) echo "usage: gbox.sh deps REQ DEPS | run CODE DEPS OUT [ASSET...] -- CMD ..." >&2; exit 2 ;;
esac
