#!/bin/bash
# The public FPNet trainer in the keyless box on DL-BoxII (11-16, H-BIGFP in PLAN.md; R-005: the public models were trained 5 h on one GPU).
#   fpnet_run.sh TAG [trainer options ...]            e.g. fpnet_run.sh bf_long --max_steps 250000 --workers 10
#   fpnet_run.sh TAG eval --ckpt PATH --out FILE      (the public evaluator on the same held-out groups)
# A job of tools/worker.sh (the GPU is CUDA_VISIBLE_DEVICES). The run directory $B/run/TAG/work keeps the trainer's files (<TAG>_resume.pt,
# _last.pt, _final.pt, _history.json): a job queued again resumes. The launcher is copied to $B/in/casmi_tools (read-only in the box; the
# box never writes there). FPNET_HOURS (default 11) is the box's time limit. Tests: tests/test_dbox.py (DBOX_DRY=1).
main() {
B=${DBOX_BASE:-/var/tmp/casmi_base}; T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); TAG=$1; shift
die() { echo "fpnet_run: $*" >&2; exit 2; }
[[ "$TAG" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$ ]] && [[ "$TAG" != *..* ]] || die "bad tag"
[[ "${CUDA_VISIBLE_DEVICES-}" =~ ^[0-2]$ ]] || die "CUDA_VISIBLE_DEVICES must be one GPU (run it as a job of tools/worker.sh)"
plain() { [ -d "$1" ] && [ ! -L "$1" ] && [ -O "$1" ]; }
plain "$B/in" && plain "$B/run" || die "no $B/in or $B/run"
for d in "$B/in/casmi_tools" "$B/run/$TAG" "$B/run/$TAG/work"; do
  if [ -e "$d" ] || [ -L "$d" ]; then plain "$d" || die "$d is not a plain directory of this user"; else mkdir "$d" || die "cannot make $d"; fi
done
rm -f "$B/in/casmi_tools/fpnet_launch.py" && cp "$T/fpnet_launch.py" "$B/in/casmi_tools/fpnet_launch.py" || die "cannot place the launcher"
bash "$T/dbox.sh" run "$TAG" --gpu "$CUDA_VISIBLE_DEVICES" --hours "${FPNET_HOURS:-11}" \
  --mount dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets:/kaggle/input/v4g --mount dmitriigluzdov__casmi26-fold-safe-fpnet:/kaggle/input/foldsafe \
  --mount fpharness:/kaggle/input/fpharness --mount casmi_tools:/kaggle/input/casmi_tools -- \
  python -I /kaggle/input/casmi_tools/fpnet_launch.py $([ "$1" = eval ] || echo --tag "$TAG") "$@"
}
main "$@"; exit $?
