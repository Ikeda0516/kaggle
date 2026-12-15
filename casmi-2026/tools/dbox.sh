#!/bin/bash
# The keyless box on DL-BoxII (11-16). The public 0.492 lineage needs about 100 GB of datasets unpacked; the local ext4 is a vhdx on C: with
# 35 GB left (review of tools/cbox.sh), so the pipeline lives on DL-BoxII under $B = /var/tmp/casmi_base (root disk; this script refuses to
# start below DBOX_MIN_FREE_GB = 150 GB free and stops a run that goes below it). Same pattern as NTL's reviewed tools/dlbox_sbx.sh:
# bubblewrap with new user / pid / ipc / uts / NETWORK namespaces, a fresh root made of /usr and /etc read-only, nothing of /home (no
# ~/.ssh, no ~/.kaggle, no repositories), an empty environment, no core dumps, a time limit.
#   dbox.sh unzip NAME      $B/zip/NAME (read-only) -> $B/in/NAME (must be empty) by tools/cbox_unzip.py under the system python3 -I; no GPU
#   dbox.sh run NAME [--gpu G] [--mount DS:/kaggle/input/PATH]... [--hours H] -- CMD ...
#       CMD with $B/run/NAME/work at /kaggle/working and $B/run/NAME/tmp at /tmp (the only writable places), each $B/in/DS read-only at
#       its /kaggle/input/... path, the Python environment $B/env (or $B/$DBOX_ENV, env_<name>; 11-20) read-only and first in PATH, one GPU at most (seen as device 0).
#       One run per NAME at a time (flock). No memory limit (bubblewrap has none; the machine has 125 GB): the box runs with
#       oom_score_adj 1000, so the kernel takes it first. Use a fresh work directory for every run.
# 11-16 review, applied: the root, /run, /var and /dev are read-only (only /dev/shm is a tmpfs: Python's semaphores need it); a seccomp
# filter (tools/dbox_seccomp.py: no nested namespaces, mount, ptrace, keyctl, bpf, io_uring, modules); a fresh session keyring; every
# inherited file descriptor closed, stdin /dev/null, at most DBOX_MAX_LOG_MB (200) of output; files of at most 64 GB; the free space is
# checked every 5 s and a breach kills the box AND removes what it was writing (run: its tmp; unzip: the output directory).
# What cannot be bounded here (no quota without the administrator): a burst faster than 5 s, GPU memory, RAM in /dev/shm.
# What a run leaves in work/ is untrusted (links, FIFOs, huge files): take single files out with tools/dbox_export.py only, never into
# a directory the box can write.
# Tests: tests/test_dbox.py (DBOX_DRY=1 prints the command one argument per line; DBOX_BASE moves $B).
main() {
B=${DBOX_BASE:-/var/tmp/casmi_base}; T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); MINFREE=${DBOX_MIN_FREE_GB:-150}
MAXLOG=$(( ${DBOX_MAX_LOG_MB:-200} * 1048576 )); FSIZE=$((64 << 30))
die() { echo "dbox: $*" >&2; exit 2; }
name_ok() { [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$ ]] && [[ "$1" != *..* ]]; }
plain_dir() { [ -d "$1" ] && [ ! -L "$1" ] && [ -O "$1" ]; }
free_gb() { df -BG --output=avail "$B" | tail -1 | tr -dc 0-9; }
cmd=$1; N=$2; [ $# -ge 2 ] || die "usage: dbox.sh unzip NAME | run NAME [--gpu G] [--mount DS:/kaggle/input/PATH]... [--hours H] -- CMD ..."
shift 2; name_ok "$N" || die "bad name"
plain_dir "$B" || die "no base directory $B of this user"
ROOT=(--unshare-user --unshare-pid --unshare-ipc --unshare-uts --unshare-net --die-with-parent --new-session
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/sbin /sbin
  --ro-bind /etc /etc --proc /proc --dir /run --dir /var --seccomp 9)
LAST=(--remount-ro /dev --remount-ro /)                                    # after every mount: nothing but the binds and /dev/shm is writable
# oom_score_adj 1000, then a fresh session keyring (keyctl(KEYCTL_JOIN_SESSION_KEYRING, NULL); `keyctl session -` would print a line)
WRAP=(choom -n 1000 -- /usr/bin/python3 -I -c 'import ctypes, os, sys; ctypes.CDLL(None).syscall(250, 1, None); os.execvp(sys.argv[1], sys.argv[1:])')
ENVV=(env -i LANG=C.UTF-8 HOME=/tmp PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=${OMP_NUM_THREADS:-16} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-16} NUMBA_NUM_THREADS=${DBOX_NUMBA_THREADS:-16} TOKENIZERS_PARALLELISM=false)   # 11-16: 36 numba threads on a loaded machine thrashed (Engine 2 hit its 4 h limit)
go() {   # go LOCKFILE CLEANDIR ARGS... : print (dry) or run under the lock, with the free-space watch
  local lock=$1 clean=$2; shift 2
  if [ -n "$DBOX_DRY" ]; then printf '%s\n' "$@"; return 0; fi
  [ "$(free_gb)" -ge "$MINFREE" ] || die "less than $MINFREE GB free under $B"
  /usr/bin/python3 -I "$T/dbox_seccomp.py" "$B/.seccomp.bpf" || die "cannot write the seccomp filter"
  exec 8>"$lock"; flock -n 8 || die "$N is already running"
  ( exec 9< "$B/.seccomp.bpf" || exit 2
    for f in /proc/$BASHPID/fd/*; do n=${f##*/}; [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt 2 ] && [ "$n" != 9 ] && eval "exec $n>&-"; done
    exec "$@" ) < /dev/null > >(head -c "$MAXLOG") 2>&1 &
  local pid=$!
  ( while sleep 5; do
      kill -0 $pid 2>/dev/null || exit 0; f=$(free_gb)
      if [ "${f:-0}" -lt "$MINFREE" ]; then
        echo "dbox: less than $MINFREE GB free: stopping $N and removing $clean" >&2; kill $pid 2>/dev/null; sleep 3; kill -9 $pid 2>/dev/null; sleep 1
        [ -n "$clean" ] && [ -d "$clean" ] && [ ! -L "$clean" ] && rm -rf --one-file-system "${clean:?}"; exit 0
      fi
    done ) > /dev/null 8>&- &
  local w=$!; wait $pid; local rc=$?; pkill -P $w 2>/dev/null; kill $w 2>/dev/null; return $rc
}
case "$cmd" in
  unzip)
    plain_dir "$B/zip/$N" || die "no directory $B/zip/$N"
    O=$B/in/$N
    if [ -e "$O" ] || [ -L "$O" ]; then plain_dir "$O" || die "$O is not a plain directory"; [ -z "$(find "$O" -mindepth 1 -print -quit 2>&1)" ] || die "$O is not empty (remove it first)"
    else plain_dir "$B/in" || die "no directory $B/in"; mkdir "$O" || die "cannot make $O"; fi
    go "$B/in/.lock_$N" "$O" "${ENVV[@]}" PATH=/usr/bin:/bin prlimit --nproc=16384 --core=0 --as=8589934592 --fsize=$FSIZE -- "${WRAP[@]}" \
      bwrap "${ROOT[@]}" --dev /dev --dir /tmp \
      --ro-bind "$B/zip/$N" /in --bind "$O" /out --ro-bind "$T/cbox_unzip.py" /tool/cbox_unzip.py --chdir /out "${LAST[@]}" \
      -- timeout -k 60 43200 /usr/bin/python3 -I /tool/cbox_unzip.py /in /out --budget_gb "${DBOX_BUDGET_GB:-150}" --keep_free_gb "$MINFREE" ;;
  run)
    plain_dir "$B/run/$N" && plain_dir "$B/run/$N/work" || die "no directory $B/run/$N/work of this user (put the program there first)"
    TMPD=$B/run/$N/tmp; if [ -e "$TMPD" ] || [ -L "$TMPD" ]; then plain_dir "$TMPD" || die "$TMPD is not a plain directory"; else mkdir "$TMPD" || die "cannot make $TMPD"; fi
    EV=${DBOX_ENV-env}                                                                 # 11-20 H-ICEFT: another environment under $B
    [[ "$EV" =~ ^env[A-Za-z0-9_]*$ ]] || die "bad DBOX_ENV (env, env_<name>)"
    plain_dir "$B/$EV" || die "no environment $B/$EV"
    gpu=""; mounts=(); hours=10
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do
      case "$1" in
        --gpu) [[ "$2" =~ ^[0-2](,[0-2])?$ ]] && [ "${2:0:1}" != "${2:2:1}" ] || die "--gpu takes 0, 1 or 2, or two different ones (G,H)"; gpu=$2; shift 2 ;;   # 11-18: two for the 0.495 notebook
        --mount) ds=${2%%:*}; tgt=${2#*:}
          name_ok "$ds" && plain_dir "$B/in/$ds" || die "no dataset directory for --mount $2"
          [[ "$tgt" =~ ^/kaggle/input(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+$ ]] && [[ "$tgt" != *..* ]] || die "a dataset is mounted only below /kaggle/input: $tgt"
          mounts+=(--ro-bind "$B/in/$ds" "$tgt"); shift 2 ;;
        --hours) [[ "$2" =~ ^[1-9][0-9]?$ ]] && [ "$2" -le 48 ] || die "--hours takes 1..48"; hours=$2; shift 2 ;;
        *) die "unknown option $1" ;;
      esac
    done
    [ "$1" = "--" ] || die "no command (-- CMD ...)"; shift; [ $# -gt 0 ] || die "no command"
    [[ "$1" != -* ]] || die "the command cannot start with '-' (timeout would take it as its option)"
    DEVS=(--dev /dev --tmpfs /dev/shm); INNER=""
    if [ -n "$gpu" ]; then
      gd=(); for g in ${gpu//,/ }; do gd+=(/dev/nvidia$g); done
      for d in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools "${gd[@]}"; do { [ -e $d ] || [ -n "$DBOX_DRY" ]; } && DEVS+=(--dev-bind $d $d); done
      INNER=0; [[ "$gpu" == *,* ]] && INNER=0,1
    fi
    PYR=(); [ -d "$HOME/.local/share/uv/python" ] && PYR=(--ro-bind "$HOME/.local/share/uv/python" "$HOME/.local/share/uv/python")
    go "$B/run/$N/.lock" "$TMPD" "${ENVV[@]}" PATH="$B/$EV/bin:/usr/local/bin:/usr/bin:/bin" CUDA_VISIBLE_DEVICES="$INNER" CUDA_DEVICE_ORDER=PCI_BUS_ID \
      prlimit --nproc=16384 --nofile=65536 --core=0 --fsize=$FSIZE -- "${WRAP[@]}" \
      bwrap "${ROOT[@]}" "${DEVS[@]}" --ro-bind /sys /sys "${PYR[@]}" --ro-bind "$B/$EV" "$B/$EV" \
      "${mounts[@]}" --bind "$B/run/$N/work" /kaggle/working --bind "$TMPD" /tmp --chdir /kaggle/working "${LAST[@]}" \
      -- timeout -k 60 "$((hours * 3600))" "$@" ;;
  *) die "usage: dbox.sh unzip NAME | run NAME [--gpu G] [--mount DS:/kaggle/input/PATH]... [--hours H] -- CMD ..." ;;
esac
}
main "$@"; exit $?
