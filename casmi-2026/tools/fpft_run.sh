#!/bin/bash
# Fine-tune / score the public FPNet with our loop in the keyless box on DL-BoxII (11-16, H-FT in PLAN.md; tools/fpft.py).
#   fpft_run.sh TAG [fpft options ...]      e.g. fpft_run.sh ft_tims3_e1 --ckpt /kaggle/input/foldsafe/fpnet_fold0.pt --epochs 1 --tims_w 3
# A job of tools/worker.sh (the GPU is CUDA_VISIBLE_DEVICES). Our tools are copied to $B/in/casmi_tools and the data is $B/in/ft_work (both
# read-only in the box); the run directory $B/run/TAG/work gets TAG/pred_{A,B,C}.npz, model.pt, result.json. Afterwards the predictions are
# taken out with tools/dbox_export.py into ~/kg/casmi/work_p10k/fp/TAG/ (the collector brings work/fp home: they are copied there too).
# Tests: tests/test_dbox.py (DBOX_DRY=1).
main() {
B=${DBOX_BASE:-/var/tmp/casmi_base}; T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); TAG=$1; shift
die() { echo "fpft_run: $*" >&2; exit 2; }
[[ "$TAG" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$ ]] && [[ "$TAG" != *..* ]] || die "bad tag"
[[ "${CUDA_VISIBLE_DEVICES-}" =~ ^[0-2]$ ]] || die "CUDA_VISIBLE_DEVICES must be one GPU (run it as a job of tools/worker.sh)"
plain() { [ -d "$1" ] && [ ! -L "$1" ] && [ -O "$1" ]; }
plain "$B/in" && plain "$B/run" || die "no $B/in or $B/run"
for d in "$B/in/casmi_tools" "$B/run/$TAG" "$B/run/$TAG/work"; do
  if [ -e "$d" ] || [ -L "$d" ]; then plain "$d" || die "$d is not a plain directory of this user"; else mkdir "$d" || die "cannot make $d"; fi
done
# 11-16: fastdata.py was missing from this list (ft_nobce_e1 failed on --fast)
for f in fpft.py fpmodel.py fprank.py cv2.py clmodel.py libsearch.py specs.py fastdata.py; do rm -f "$B/in/casmi_tools/$f" && cp "$T/$f" "$B/in/casmi_tools/$f" || die "cannot place $f"; done
bash "$T/dbox.sh" run "$TAG" --gpu "$CUDA_VISIBLE_DEVICES" --hours "${FPFT_HOURS:-11}" \
  --mount dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets:/kaggle/input/v4g --mount dmitriigluzdov__casmi26-fold-safe-fpnet:/kaggle/input/foldsafe \
  --mount ft_work:/kaggle/input/ft_work --mount casmi_tools:/kaggle/input/casmi_tools -- \
  python -I /kaggle/input/casmi_tools/fpft.py --tag "$TAG" --work /kaggle/input/ft_work --out /kaggle/working "$@"; rc=$?
[ -n "$DBOX_DRY" ] && exit $rc
for d in "$HOME/kg/casmi/work_p10k/fp/$TAG" "$HOME/kg/casmi/work/fp/$TAG"; do mkdir -p "$d"
  for f in pred_A.npz pred_B.npz pred_C.npz result.json args.json; do python3 -I "$T/dbox_export.py" "$B/run/$TAG/work" "$TAG/$f" "$d/$f" --max_mb 200 > /dev/null 2>&1; done; done
exit $rc
}
main "$@"; exit $?
