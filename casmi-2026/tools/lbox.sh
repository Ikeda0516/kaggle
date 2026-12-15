#!/bin/bash
# 11-24 (user: 「常に4つのGPUが有効活用できるように」): tools/dbox.sh's `run` for THIS machine, which has no bubblewrap: the public notebook
# runs in a Docker container (image casmi:cu128, python 3.13 = the DL-BoxII environment's) with --network none, --read-only, all
# capabilities dropped, this user's uid, one GPU; datasets $B/in/DS read-only below /kaggle/input, $B/run/NAME/work at /kaggle/working and
# $B/run/NAME/tmp at /tmp the only writable binds; the mirrored environment's site-packages ($B/env, copied from DL-BoxII without its
# symlinks) read-only at /env on PYTHONPATH ('jupyter X' becomes 'python3 -m X': the env's scripts point at DL-BoxII's python).
#   lbox.sh run NAME [--gpu G] [--mount DS:/kaggle/input/PATH]... [--hours H] -- CMD ...      (LBOX_DRY=1 prints the docker command)
# tools/base_run.sh uses it with BASE_RUNNER=lbox.sh. Tests: tests/test_lbox.py.
set -u
B=${DBOX_BASE:-/home/yuma/kg/casmi/casmi_base}; IMG=${LBOX_IMG:-casmi-gbox:1}   # = casmi:cu128 + libXrender (the notebook's RDKit drawing)
die() { echo "lbox: $*" >&2; exit 2; }
name_ok() { [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$ ]] && [[ "$1" != *..* ]]; }
plain_dir() { [ -d "$1" ] && [ ! -L "$1" ] && [ -O "$1" ]; }
D() { if [ -n "${LBOX_DRY-}" ]; then printf '%s\n' docker "$@"; return 0; fi
      if id -nG | grep -qw docker; then docker "$@"; else local t; t=$(mktemp /tmp/lbox.XXXXXX); printf '%q ' docker "$@" > $t; sg docker -c "bash $t"; local rc=$?; rm -f $t; return $rc; fi; }
[ $# -ge 2 ] && [ "$1" = run ] || die "usage: lbox.sh run NAME [--gpu G] [--mount DS:/kaggle/input/PATH]... [--hours H] -- CMD ..."
N=$2; shift 2; name_ok "$N" || die "bad name"
plain_dir "$B/run/$N/work" || die "no directory $B/run/$N/work of this user"
SP=$B/env/lib/python3.13/site-packages; plain_dir "$SP" || die "no environment $SP"
TMPD=$B/run/$N/tmp; [ -e "$TMPD" ] || mkdir "$TMPD" || die "cannot make $TMPD"; plain_dir "$TMPD" || die "$TMPD is not a plain directory"
gpu=""; V=(); hours=10
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in
    --gpu) [[ "${2-}" =~ ^[0-2]$ ]] || die "--gpu takes one of 0..2"; gpu=$2; shift 2 ;;
    --mount) ds=${2%%:*}; tgt=${2#*:}
      name_ok "$ds" && plain_dir "$B/in/$ds" || die "no dataset directory for --mount $2"
      [[ "$tgt" =~ ^/kaggle/input(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+$ ]] && [[ "$tgt" != *..* ]] || die "a dataset is mounted only below /kaggle/input: $tgt"
      V+=(-v "$B/in/$ds:$tgt:ro"); shift 2 ;;
    --hours) [[ "${2-}" =~ ^[1-9][0-9]?$ ]] && [ "$2" -le 48 ] || die "--hours takes 1..48"; hours=$2; shift 2 ;;
    *) die "unknown option $1" ;;
  esac
done
[ "${1-}" = "--" ] || die "no command (-- CMD ...)"; shift; [ $# -gt 0 ] || die "no command"
[[ "$1" != -* ]] || die "the command cannot start with '-'"
CMD=("$@"); [ "$1" = jupyter ] && CMD=(python3 -m "$2" "${@:3}")   # jupyter nbconvert ... -> python3 -m nbconvert ...
G=(); [ -n "$gpu" ] && G=(--gpus "device=$gpu")
D run --rm --name "lbox_$N" --network none --read-only --cap-drop ALL --security-opt no-new-privileges --ipc private --shm-size 16g \
  --user "$(id -u):$(id -g)" "${G[@]}" --memory "${LBOX_MEM:-80g}" --pids-limit 16384 \
  -e HOME=/tmp -e LANG=C.UTF-8 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/env -e OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} \
  -e NUMBA_NUM_THREADS=${DBOX_NUMBA_THREADS:-12} -e TOKENIZERS_PARALLELISM=false -e CUDA_VISIBLE_DEVICES=0 \
  -v "$SP:/env:ro" "${V[@]}" -v "$B/run/$N/work:/kaggle/working" -v "$TMPD:/tmp" -w /kaggle/working \
  "$IMG" timeout -k 60 "$((hours * 3600))" "${CMD[@]}"
