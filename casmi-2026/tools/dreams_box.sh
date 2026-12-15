#!/bin/bash
# 11-26 H-DREAMSNET (PLAN.md): run tools/dreams_embed.py in the image casmi-dreams:1 as a box: no network, read-only root, every
# capability dropped, the weights (pickles) read-only at /w, the input parquet's directory read-only at /in, an output directory at /out.
# usage: tools/dreams_box.sh GPU IN_PARQUET OUT_DIR KEYS [extra args]   (weights: $DREAMS_W, default /home/yuma/kg/casmi/ext/dreams_w)
set -eu
G=$1; IN=$(readlink -f "$2"); OUT=$3; K=$4; shift 4
W=${DREAMS_W:-/home/yuma/kg/casmi/ext/dreams_w}; R=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$W/embedding_model.ckpt" ] && [ -f "$W/ssl_model.ckpt" ] || { echo "no weights in $W"; exit 2; }
mkdir -p "$OUT"
D() { if id -nG | grep -qw docker; then docker "$@"; else local t; t=$(mktemp); printf '%q ' docker "$@" > $t; sg docker -c "bash $t"; local rc=$?; rm -f $t; return $rc; fi; }
D run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --user $(id -u):$(id -g) --gpus device=$G \
  --shm-size 16g --memory 48g --pids-limit 4096 --tmpfs /tmp:rw,size=8g -e HOME=/tmp -e MPLCONFIGDIR=/tmp -e NUMBA_CACHE_DIR=/tmp \
  -v "$W":/w:ro -v "$(dirname "$IN")":/in:ro -v "$(readlink -f "$OUT")":/out -v "$R/tools/dreams_embed.py":/tool/dreams_embed.py:ro \
  casmi-dreams:1 python -I /tool/dreams_embed.py --parquet "/in/$(basename "$IN")" --out /out --keys "$K" "$@"
