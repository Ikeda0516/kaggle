#!/bin/bash
# Move listed files to the shared lab server (PLAN.md 11-29, user: 「C:ドライブが圧迫しないように…/large/GROUP/aaa/mmの方を使ってください」,
# 「仮想ディスクの中についても、mdxに転送するなどして、可能な限り空きを作ってください」).
# Only /large/GROUP/aaa/mm/offload is ever touched there: neutral names (the admin's request), umask 077, directory 0700, no unpacking on the server.
# A local file is deleted ONLY after the tar was read back (streamed, not unpacked) and every file's sha256 matched; any problem deletes nothing.
#   offload_mm.sh send NAME LISTFILE         repo-relative paths, one per line -> NAME.tar; names in logs/cleanup_offload_NAME.txt
#   offload_mm.sh send-data NAME LISTFILE    the same for /home/yuma/kg/casmi (only the prefixes of data_ok)
#   offload_mm.sh send-image NAME IMAGE      docker save of an own unused image -> NAME.tar, then docker image rm
#   offload_mm.sh restore NAME PATH | restore-data NAME PATH     bring one file back (never overwrites)
#   offload_mm.sh list | where               what is there | the fixed destination
# Restore an image: ssh mdx-cpu 'cat /large/GROUP/aaa/mm/offload/NAME.tar' | docker load
# Tests: tests/test_offload_mm.py (OFFLOAD_TEST=1 replaces ssh, docker and the paths; without it the OFFLOAD_* variables are ignored).
set -uo pipefail
R=/mnt/c/Users/xlq/large/kg/casmi; K=/home/yuma/kg/casmi; H=mdx-cpu; D=/large/GROUP/aaa/mm/offload
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30); DK=docker; TMP=$K/work
if [ "${OFFLOAD_TEST:-}" = 1 ]; then R=$OFFLOAD_REPO; K=${OFFLOAD_DATA:-/nonexistent}; D=$OFFLOAD_REMOTE; SSH=("$OFFLOAD_SSH"); DK=${OFFLOAD_DOCKER:-false}; TMP=$OFFLOAD_TMP; fi
LOGS=$R/logs
die() { echo "offload_mm: $*" >&2; exit 2; }
name_ok() { [[ "$1" =~ ^[a-z0-9_]{3,40}$ ]] && ! [[ "$1" =~ (kaggle|casmi|enveda) ]]; }
path_ok() { # BASE PATH: a plain single-link file below BASE, no symlink on the way, no credential-like name
  local b=$1 p=$2
  [[ -n "$p" && "$p" != /* && "$p" != *..* && "$p" != *\\* && "$p" != *$'\n'* ]] || return 1
  case "${p##*/}" in kaggle.json|*.env|.env*|id_*|*token*|*credential*|*.pem|*.key) return 1;; esac
  [ -f "$b/$p" ] && [ ! -L "$b/$p" ] && [ "$(stat -c %h "$b/$p")" = 1 ] || return 1
  local d=$p; while [[ "$d" == */* ]]; do d=${d%/*}; [ ! -L "$b/$d" ] || return 1; done; }
repo_ok() { case "$1" in .claude/*|.git*|tools/*|tests/*|exp/*|jobq/*|oof/*|docs/*|docker/*|conf/*|src/*|research/*) return 1;; esac; path_ok "$R" "$1"; }
data_ok() { # an allow-list: derived caches and downloads without a live reader; never results, keys or live inputs
  case "$1" in work/dreams/*|work/zipdl/*|data/zip509/*|ext/*|kaggle_ds/*) ;;
    casmi_base/run/*/spec_mz.npy|casmi_base/run/*/spec_it.npy|casmi_base/run/*/spec_meta.parquet) ;; *) return 1;; esac; path_ok "$K" "$1"; }
prepare() { "${SSH[@]}" "$H" "umask 077; mkdir -p \"$D\" && chmod 700 \"$D\" && [ ! -e \"$D/$1.tar\" ] && [ ! -e \"$D/$1.tar.part\" ]" < /dev/null || die "cannot prepare $D, or $1.tar(.part) exists already"; }
finish() { "${SSH[@]}" "$H" "mv -n \"$D/$1.tar.part\" \"$D/$1.tar\" && [ -e \"$D/$1.tar\" ] && [ ! -e \"$D/$1.tar.part\" ]" < /dev/null || die "cannot finish $1.tar; nothing deleted"; }
send() { # BASE CHECK NAME LIST
  local B=$1 ok=$2 N=$3 L=$4 p d n; name_ok "$N" || die "bad name (3-40 of a-z 0-9 _, neutral)"; [ -s "$L" ] || die "no list"
  mapfile -t P < <(grep -v '^$' "$L" | LC_ALL=C sort -u); [ ${#P[@]} -gt 0 ] || die "empty list"
  for p in "${P[@]}"; do $ok "$p" || die "refused path: $p"; done
  cd "$B" || die "no base directory"; W=$(mktemp -d "$TMP/offload.XXXXXX") || die "no work directory"; trap 'rm -rf "$W"' EXIT
  printf '%s\0' "${P[@]}" > "$W/list0"
  xargs -0 -a "$W/list0" sh -c 'find "$@" -maxdepth 0 -size -50M -print0' _ | xargs -0 -r grep -lE 'KGAT_[A-Za-z0-9]{8}|"key" *: *"[0-9a-f]{32}"|sk-ant-[A-Za-z0-9-]{8}|hf_[A-Za-z0-9]{20}|BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20}' -- > "$W/hits" 2>/dev/null
  [ -s "$W/hits" ] && die "$(wc -l < "$W/hits") file(s) look like they hold a credential: nothing sent"
  xargs -0 -a "$W/list0" sha256sum -b -- | LC_ALL=C sort > "$W/sha"; [ "$(wc -l < "$W/sha")" = "${#P[@]}" ] || die "cannot read every file"
  prepare "$N"
  tar --null --verbatim-files-from -T "$W/list0" -cf - | "${SSH[@]}" "$H" "umask 077; cat > \"$D/$N.tar.part\"" || die "sending failed; nothing deleted"
  "${SSH[@]}" "$H" "cat \"$D/$N.tar.part\"" < /dev/null | tee >(sha256sum | cut -c1-64 > "$W/tarsha") \
    | tar -xf - --to-command='printf "%s *%s\n" "$(sha256sum | cut -c1-64)" "$TAR_FILENAME"' > "$W/back" || die "the read-back is damaged; nothing deleted"
  LC_ALL=C sort "$W/back" | cmp -s - "$W/sha" || die "a file differs after the read-back; nothing deleted"
  finish "$N"
  sha256sum --quiet --strict -c "$W/sha" || die "a local file changed meanwhile; nothing deleted (the copy stays)"
  for n in 1 2 3 4 5; do [ -s "$W/tarsha" ] && break; sleep 1; done
  { echo "# $(date '+%m-%d %H:%M') sent to $H:$D/$N.tar (tar sha256 $(cat "$W/tarsha")); deleted from $B (sha256 *path):"; cat "$W/sha"; } >> "$LOGS/cleanup_offload_$N.txt" || die "cannot write the log; nothing deleted"
  for p in "${P[@]}"; do rm -f -- "$p"; d=${p%/*}; while [[ "$d" == */* ]] && rmdir -- "$d" 2>/dev/null; do d=${d%/*}; done; done
  echo "moved ${#P[@]} files to $H:$D/$N.tar"; }
restore() { # BASE NAME PATH
  local B=$1 N=$2 p=$3 want; name_ok "$N" || die "bad name"; [[ "$p" != /* && "$p" != *..* && -n "$p" ]] || die "bad path"
  [ ! -e "$B/$p" ] || die "$p exists here: not overwritten"
  want=$(sed -n 's/^\([0-9a-f]\{64\}\) \*/\1 /p' "$LOGS/cleanup_offload_$N.txt" 2>/dev/null | awk -v p="$p" 'substr($0, 66) == p {print $1}' | tail -1)
  [ -n "$want" ] || die "$p is not in logs/cleanup_offload_$N.txt"
  mkdir -p "$B/$(dirname "$p")" && T=$(mktemp "$B/$(dirname "$p")/.offload.XXXXXX") || die "no work file"; trap 'rm -f "$T"' EXIT
  "${SSH[@]}" "$H" "cat \"$D/$N.tar\"" < /dev/null | tar -xOf - -- "$p" > "$T" || die "cannot read $p from $N.tar"
  [ "$(sha256sum < "$T" | cut -c1-64)" = "$want" ] || die "$p differs from the recorded sha256"
  chmod 644 "$T"; mv -n "$T" "$B/$p" && [ -e "$B/$p" ] && echo "restored $p"; }
case "${1:-}" in
where) echo "$H:$D";;
list) "${SSH[@]}" "$H" "ls -l \"$D\" 2>/dev/null" < /dev/null;;
send)
  if [ "${OFFLOAD_TEST:-}" != 1 ]; then
    docker ps --format '{{.Names}}' | grep -qE '^casmi-agent-[0-9]{8}' && die "an unattended research run is reading the repository: try later"
  fi
  send "$R" repo_ok "${2:-}" "${3:-}";;
send-data) send "$K" data_ok "${2:-}" "${3:-}";;
restore) restore "$R" "${2:-}" "${3:-}";;
restore-data) restore "$K" "${2:-}" "${3:-}";;
send-image)
  N=${2:-}; I=${3:-}; name_ok "$N" || die "bad name"; case "$I" in casmi-dreams:1) ;; *) die "not an own unused image: $I";; esac
  [ -z "$("$DK" ps -aq --filter "ancestor=$I")" ] || die "$I has a container: kept"
  id=$("$DK" image inspect --format '{{.Id}}' "$I") || die "no image $I"; W=$(mktemp -d "$TMP/offload.XXXXXX") || die "no work directory"; trap 'rm -rf "$W"' EXIT
  prepare "$N"
  "$DK" save "$I" | tee >(sha256sum | cut -c1-64 > "$W/a") | "${SSH[@]}" "$H" "umask 077; cat > \"$D/$N.tar.part\"" || die "sending failed; the image stays"
  "${SSH[@]}" "$H" "cat \"$D/$N.tar.part\"" < /dev/null | tee >(sha256sum | cut -c1-64 > "$W/b") | tar -tf - > "$W/names" || die "the read-back is damaged; the image stays"
  for n in 1 2 3 4 5; do [ -s "$W/a" ] && [ -s "$W/b" ] && break; sleep 1; done
  [ -s "$W/a" ] && cmp -s "$W/a" "$W/b" && [ -s "$W/names" ] || die "the copy differs; the image stays"
  finish "$N"
  echo "# $(date '+%m-%d %H:%M') docker image $I ($id) -> $H:$D/$N.tar (sha256 $(cat "$W/a")); removed here. Restore: ssh $H 'cat $D/$N.tar' | docker load" >> "$LOGS/cleanup_offload_$N.txt" || die "cannot write the log; the image stays"
  "$DK" image rm "$I" > /dev/null && echo "moved image $I to $H:$D/$N.tar";;
*) die "usage: send|send-data NAME LISTFILE | send-image NAME IMAGE | restore|restore-data NAME PATH | list | where";;
esac
