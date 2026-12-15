#!/bin/bash
# 11-27 Trust CV v3 (PLAN.md): build the two substitute inputs of one CV set T (cv2a | cv2b) from the scorers retrained on that set's own train
# ($B/in/kitout_kitlf_v1_T, kitout_kitlf_v80_T by tools/kit_run.sh with KIT_COMP=T_comp). usage: kitlf_assemble.sh T
#   $B/in/kitlf_v1  = the sanpier kit dataset with casmi_spectrum_model_v1/final_model.pt replaced (the chain's base bundle; its sha pin fails ->
#                     the notebook's fallback takes the bundle under .../casmi-spectrum-model-v1/, which is this one)
#   $B/in/kitlf_v80 = popwenman's v80 kernel output with casmi_spectrum_model_ours_v80/{final_model.pt,config_used.json} AND kit_staged/final_model.pt
#                     (a copy of the v1 bundle that would otherwise still match the pin) replaced
# Everything else stays byte-identical. Idempotent (a finished build leaves kitlf_*/BUILT); one builder at a time (flock).
set -eu; B=${DBOX_BASE:-/var/tmp/casmi_base}; I=$B/in; T=$1; [[ "$T" =~ ^(cv2a|cv2b)$ ]] || { echo "kitlf_assemble: T is cv2a or cv2b" >&2; exit 2; }
exec 9> "$B/kitlf_assemble.lock"; flock 9
for t in kitlf_v1_$T kitlf_v80_$T; do [ -f "$I/kitout_$t/final_model.pt" ] || { echo "kitlf_assemble: no $I/kitout_$t/final_model.pt" >&2; exit 2; }; done
if [ ! -f "$I/kitlf_v1_$T/BUILT" ]; then
  rm -rf "$I/kitlf_v1_$T"; cp -a "$I/sanpier__casmi-spectrum-model-v1" "$I/kitlf_v1_$T"; M="$I/kitlf_v1_$T/casmi_spectrum_model_v1"
  rm -f "$M/final_model.pt" "$M/best_validation_model.pt" "$M/last_validation_model.pt"; cp "$I/kitout_kitlf_v1_$T/final_model.pt" "$M/final_model.pt"
  [ "$(find "$I/kitlf_v1_$T" -name final_model.pt | wc -l)" = 1 ] || { echo "kitlf_assemble: more than one final_model.pt in kitlf_v1_$T" >&2; exit 2; }
  sha256sum "$M/final_model.pt" > "$I/kitlf_v1_$T/BUILT"
fi
if [ ! -f "$I/kitlf_v80_$T/BUILT" ]; then
  rm -rf "$I/kitlf_v80_$T"; cp -a "$I/kernel__popwenman__casmi26-scorer-train-v80" "$I/kitlf_v80_$T"
  O="$I/kitlf_v80_$T/casmi_spectrum_model_ours_v80"; S="$I/kitlf_v80_$T/kit_staged"
  rm -f "$O/final_model.pt" "$O/best_validation_model.pt" "$O/last_validation_model.pt" "$O/config_used.json" "$S/final_model.pt" "$S/best_validation_model.pt" "$S/last_validation_model.pt"
  cp "$I/kitout_kitlf_v80_$T/final_model.pt" "$O/final_model.pt"; cp "$I/kitout_kitlf_v80_$T/config_used.json" "$O/config_used.json"
  cp "$I/kitout_kitlf_v1_$T/final_model.pt" "$S/final_model.pt"
  [ "$(find "$I/kitlf_v80_$T" -name final_model.pt | wc -l)" = 2 ] || { echo "kitlf_assemble: expected 2 final_model.pt in kitlf_v80_$T" >&2; exit 2; }
  sha256sum "$O/final_model.pt" "$S/final_model.pt" > "$I/kitlf_v80_$T/BUILT"
fi
cat "$I/kitlf_v1_$T/BUILT" "$I/kitlf_v80_$T/BUILT"
