#!/bin/bash
# 11-27 H-509LF (PLAN.md): build the two extra substitute inputs that the 0.509 notebook needs for one CV set T (cv2a | cv2b), besides the
# kitlf_v1_T / kitlf_v80_T of exp/2026-11-27/kitlf_assemble.sh (run first, here). usage: kitlf_assemble509.sh T
#   $B/in/kitlf_v2_T = bgunshui's scorer-v2 dataset with final_model.pt replaced by the retrained v80 one ($B/in/kitout_kitlf_v80_T): v2 and v80
#                      were trained with the very same config_used.json (every key equal, same seed), so one retrain stands for both
#   $B/in/kitlf_x1_T = ishankarnick's scorer-x1full dataset with final_model.pt replaced by $B/in/kitout_kitlf_x1_T (tools/kit_run.sh with
#                      --refit_only_epochs 210, the x1full recipe)
# The notebook finds both by glob (casmi26-scorer-v2-model/**/final_model.pt, casmi-scorer-x1full/**/final_model.pt), no sha pin; their
# config_used.json stay the originals (the architecture keys equal the kit's). Idempotent (BUILT), one builder at a time (flock).
# Tests: tests/test_kitlf_assemble509.py
set -eu; B=${DBOX_BASE:-/var/tmp/casmi_base}; I=$B/in; T=${1:-}; H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ "$T" =~ ^(cv2a|cv2b)$ ]] || { echo "kitlf_assemble509: T is cv2a or cv2b" >&2; exit 2; }
bash "$H/kitlf_assemble.sh" "$T" > /dev/null
exec 9> "$B/kitlf_assemble.lock"; flock 9
one() {  # one NAME SRC_DATASET MODEL_FROM
  local d="$I/$1" s="$I/$2" m="$3"
  [ -f "$m" ] && [ ! -L "$m" ] || { echo "kitlf_assemble509: no $m" >&2; exit 2; }
  [ -d "$s" ] && [ ! -L "$s" ] || { echo "kitlf_assemble509: no $s" >&2; exit 2; }
  [ -f "$d/BUILT" ] && return 0
  rm -rf "$d"; cp -a "$s" "$d"
  [ "$(find "$d" -name final_model.pt | wc -l)" = 1 ] || { echo "kitlf_assemble509: expected 1 final_model.pt in $d" >&2; rm -rf "$d"; exit 2; }
  local f; f=$(find "$d" -name final_model.pt); rm -f "$f"; cp "$m" "$f"
  sha256sum "$f" > "$d/BUILT"
}
one "kitlf_v2_$T" bgunshui__casmi26-scorer-v2-model "$I/kitout_kitlf_v80_$T/final_model.pt"
one "kitlf_x1_$T" ishankarnick__casmi-scorer-x1full "$I/kitout_kitlf_x1_$T/final_model.pt"
cat "$I/kitlf_v1_$T/BUILT" "$I/kitlf_v80_$T/BUILT" "$I/kitlf_v2_$T/BUILT" "$I/kitlf_x1_$T/BUILT"
