#!/bin/bash
# 11-27 H-AUTOLAB (PLAN.md; user 11-27: 「論文の調査を継続して行い、Trust CVを改善しそうなものを実装する」): run ONE experiment whose code
# was written by the unattended research run (untrusted, like a public notebook) inside the keyless, network-less GPU box on DL-BoxII.
#   agentrun.sh NAME HOURS      (a job of tools/gside.sh; CUDA_VISIBLE_DEVICES = one GPU)
# 1. box agentrun_NAME: python -I /kaggle/input/agentcode/main.py with $B/in/agentcode_NAME (placed by tools/agentlab_gate.py),
#    $B/in/agentpack (/kaggle/input/agentpack) and $B/in/comp_full (/kaggle/input/comp) read-only, time limit HOURS (1..8);
# 2. its work/out is moved to $B/in/agentout_NAME and a SECOND box agentpost_NAME (1 h) runs tools/agentpost.py on it (review fix 11-27:
#    untrusted parquet / JSON are parsed only inside a box) -> strict TSVs of pack ids, InChIKey-14s and numbers;
# 3. only post/{rerank_keys,cvweights,notes,post}.tsv leave the box (tools/dbox_export.py, <= 20 MB each) into ~/casmi/agentlab/out/NAME/,
#    then MANIFEST (sha256 of each), then rc -- the copy back (tools/casmi_feed.py) takes the data first and the markers after.
# One run per NAME (flock before anything is touched); every directory the boxes wrote is made writable and removed, an ALERT file if not.
# Tests: tests/test_gside.py (DBOX_DRY=1).
main() {
B=${DBOX_BASE:-/var/tmp/casmi_base}; T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); N=${1:-}; H=${2:-}
die() { echo "agentrun: $*" >&2; exit 2; }
[[ "$N" =~ ^[a-z0-9_]{3,40}$ ]] || die "bad name"; [[ "$H" =~ ^[1-8]$ ]] || die "hours 1..8"
[[ "${CUDA_VISIBLE_DEVICES-}" =~ ^[0-2]$ ]] || die "CUDA_VISIBLE_DEVICES must be one GPU"
[ -d "$B/run" ] && [ ! -L "$B/run" ] || die "no $B/run"
exec 7> "$B/run/.agentrun_$N.lock"; flock -n 7 || die "$N is already running"
C="$B/in/agentcode_$N"; [ -d "$C" ] && [ ! -L "$C" ] && [ -O "$C" ] && [ -f "$C/main.py" ] && [ ! -L "$C/main.py" ] || die "no code $C/main.py"
[ -f "$B/in/agentpack/sets.json" ] && [ ! -L "$B/in/agentpack" ] || die "no data pack"
# 11-28 H-CONTRAST-V3: AGENT_COMP=<set>_comp mounts that CV set's chain train (its query rows removed) instead of comp_full
CM=${AGENT_COMP:-comp_full}; [[ "$CM" =~ ^([a-z0-9]{2,12}_comp|comp_full)$ ]] && [ -d "$B/in/$CM" ] && [ ! -L "$B/in/$CM" ] || die "bad AGENT_COMP"
O=${AGENTLAB_OUT:-$HOME/casmi/agentlab/out}/$N; mkdir -p "$O"; rm -f "$O"/*
R=agentrun_$N; W="$B/run/$R/work"; P=agentpost_$N; PW="$B/run/$P/work"; AO="$B/in/agentout_$N"; AT="$B/in/agenttools_$N"
wipe() { local d; for d in "$@"; do [ -e "$d" ] || continue; chmod -R u+rwX "$d" 2>/dev/null; rm -rf --one-file-system "$d" 2>/dev/null
  [ -e "$d" ] && echo "$(date '+%m-%d %H:%M') agentrun $N: could not remove $d" >> "$HOME/casmi/logs/AGENTRUN_ALERT"; done; return 0; }
wipe "$W" "$AO" "$PW" "$AT" "$B/run/$R/tmp" "$B/run/$P/tmp"; mkdir -p "$W/out" "$PW" "$AT" || die "cannot prepare the work directories"
cp "$T/agentpost.py" "$T/metric.py" "$AT/" || die "cannot place agentpost.py"          # 11-27 review fix: a directory of this run only
echo "$(date '+%m-%d %H:%M:%S') agentrun $N start gpu $CUDA_VISIBLE_DEVICES hours $H comp $CM"
bash "$T/dbox.sh" run "$R" --gpu "$CUDA_VISIBLE_DEVICES" --hours "$H" --mount "agentcode_$N:/kaggle/input/agentcode" \
  --mount agentpack:/kaggle/input/agentpack --mount "$CM:/kaggle/input/comp" -- python -I /kaggle/input/agentcode/main.py; rc=$?
echo "$(date '+%m-%d %H:%M:%S') agentrun $N box rc=$rc"
# 11-27 review fix: the link test comes BEFORE any chmod (chmod -R follows a link given on its command line)
if [ -z "${DBOX_DRY-}" ] && [ -d "$W/out" ] && [ ! -L "$W/out" ]; then chmod -R u+rwX "$W/out" 2>/dev/null; mv "$W/out" "$AO" || mkdir -p "$AO"; else mkdir -p "$AO"; fi
bash "$T/dbox.sh" run "$P" --hours 1 --mount "agentout_$N:/kaggle/input/agentout" --mount agentpack:/kaggle/input/agentpack \
  --mount "agenttools_$N:/kaggle/input/casmi_tools" -- python -I /kaggle/input/casmi_tools/agentpost.py; prc=$?
[ -n "${DBOX_DRY-}" ] && exit $rc
echo "$(date '+%m-%d %H:%M:%S') agentrun $N post rc=$prc"
for f in rerank_keys.tsv cvweights.tsv notes.tsv post.tsv; do
  python3 -I "$T/dbox_export.py" "$PW" "post/$f" "$O/$f" --max_mb 20 > /dev/null 2>&1 && echo "exported $f" || echo "no $f"; done
wipe "$W" "$AO" "$PW" "$AT" "$B/run/$R/tmp" "$B/run/$P/tmp"
( cd "$O" && sha256sum -- *.tsv 2>/dev/null; sha256sum "$B/in/agentpack/sets.json" | sed 's#  .*#  PACK_SETS_JSON#' ) > "$O/MANIFEST.tmp" && mv "$O/MANIFEST.tmp" "$O/MANIFEST"
echo "$rc $prc" > "$O/rc.tmp" && mv "$O/rc.tmp" "$O/rc"
exit $rc
}
main "$@"; exit $?
