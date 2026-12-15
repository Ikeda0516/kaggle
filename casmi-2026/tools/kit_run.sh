#!/bin/bash
# 11-27 Trust CV v3 (PLAN.md): train the public scorer kit in the keyless box on DL-BoxII on $B/in/trainlf_comp (tools/trainlf.py: the
# competition train without the CV queries' spectra and the hidden CV answers), as a job of tools/worker.sh (GPU = CUDA_VISIBLE_DEVICES).
#   kit_run.sh TAG EPOCHS HOLDOUT_HOURS REFIT_HOURS      e.g. kit_run.sh kitlf_v80 80 5 6  (popwenman v80) / kit_run.sh kitlf_v1 16 3 3 (sanpier v1)
# tools/kit_train.py is copied to $B/in/casmi_tools; the run writes $B/run/TAG/out/. The model files are then taken out one by one with
# tools/dbox_export.py into $B/in/kitout_TAG/ (read later by exp/2026-11-27/lane_505lf.sh). Tests: tests/test_dbox.py (DBOX_DRY=1).
# 11-27: KIT_RUNNER=lbox.sh (this machine's Docker box; DBOX_BASE=/home/yuma/kg/casmi/casmi_base), KIT_COMP = the competition directory of $B/in
# (default trainlf_comp), KIT_ARGS = more kit_train.py options (e.g. --drop /kaggle/input/casmi_tools/kitlf_drop.json --refit_only_epochs 210).
main() {
B=${DBOX_BASE:-/var/tmp/casmi_base}; T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); TAG=$1; EP=$2; HH=$3; RH=$4
die() { echo "kit_run: $*" >&2; exit 2; }
[ $# -eq 4 ] || die "usage: kit_run.sh TAG EPOCHS HOLDOUT_HOURS REFIT_HOURS"
[[ "$TAG" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$ ]] && [[ "$TAG" != *..* ]] || die "bad tag"
[[ "$EP" =~ ^[0-9]{1,4}$ ]] && [[ "$HH" =~ ^[0-9]{1,2}(\.[0-9]+)?$ ]] && [[ "$RH" =~ ^[0-9]{1,2}(\.[0-9]+)?$ ]] || die "bad epochs / hours"
[[ "${CUDA_VISIBLE_DEVICES-}" =~ ^[0-2]$ ]] || die "CUDA_VISIBLE_DEVICES must be one GPU (run it as a job of tools/worker.sh)"
plain() { [ -d "$1" ] && [ ! -L "$1" ] && [ -O "$1" ]; }
plain "$B/in" && plain "$B/run" || die "no $B/in or $B/run"
for d in "$B/in/casmi_tools" "$B/run/$TAG" "$B/run/$TAG/work"; do
  if [ -e "$d" ] || [ -L "$d" ]; then plain "$d" || die "$d is not a plain directory of this user"; else mkdir "$d" || die "cannot make $d"; fi
done
RUNNER=${KIT_RUNNER:-dbox.sh}; [[ "$RUNNER" =~ ^(dbox|lbox)\.sh$ ]] || die "KIT_RUNNER is dbox.sh or lbox.sh"
KC=${KIT_COMP:-trainlf_comp}; [[ "$KC" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$ ]] && [[ "$KC" != *..* ]] || die "bad KIT_COMP"
read -r -a XA <<< "${KIT_ARGS-}"; for x in "${XA[@]}"; do [[ "$x" =~ ^(--[a-z_]+|[A-Za-z0-9_./-]+)$ ]] && [[ "$x" != *..* ]] || die "bad KIT_ARGS item $x"; done
# lbox puts the mirrored environment on PYTHONPATH (/env), which -I would ignore: -P there (no script/cwd on sys.path), -I in dbox
PYF=-I; [ "$RUNNER" = lbox.sh ] && PYF=-P
rm -f "$B/in/casmi_tools/kit_train.py" && cp "$T/kit_train.py" "$B/in/casmi_tools/kit_train.py" || die "cannot place kit_train.py"
bash "$T/$RUNNER" run "$TAG" --gpu "$CUDA_VISIBLE_DEVICES" --hours "${KIT_HOURS:-11}" \
  --mount sanpier__casmi-spectrum-model-v1:/kaggle/input/datasets/sanpier/casmi-spectrum-model-v1 \
  --mount "$KC":/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra --mount casmi_tools:/kaggle/input/casmi_tools -- \
  python "$PYF" /kaggle/input/casmi_tools/kit_train.py --epochs "$EP" --holdout_hours "$HH" --refit_hours "$RH" --out /kaggle/working/out "${XA[@]}"; rc=$?
[ -n "${DBOX_DRY-}${LBOX_DRY-}" ] && exit $rc
D="$B/in/kitout_$TAG"; mkdir -p "$D"
for f in final_model.pt best_validation_model.pt config_used.json training_result.json data_audit.json model.py features.py; do
  python3 -I "$T/dbox_export.py" "$B/run/$TAG/work" "out/$f" "$D/$f" --max_mb 200 > /dev/null 2>&1 || echo "kit_run: export of $f refused" >&2; done
ls -la "$D"; exit $rc
}
main "$@"; exit $?
