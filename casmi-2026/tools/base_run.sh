#!/bin/bash
# Run the public 0.492 pipeline UNCHANGED in the keyless box on DL-BoxII (11-16; what it needs: research/kaggle/20261116-base-runtime.md).
#   base_run.sh RUN COMP
# RUN: $B/run/RUN/work must hold the notebook as nb.ipynb (untrusted data; it is executed only inside the box).
# COMP: $B/in/COMP = the competition directory (test.parquet, train.parquet, sample_submission.csv; tools/cvtest.py makes a CV one).
# Every input dataset ($B/in/<owner>__<slug>, unpacked by tools/dbox.sh unzip) is mounted where Kaggle mounts it. The GPU is the worker's
# (CUDA_VISIBLE_DEVICES: this script is a job of tools/worker.sh; header "# timeout:" above BASE_HOURS). Output: $B/run/RUN/work/
# (submission.csv and the evidence files), taken out one file at a time with tools/dbox_export.py.
# Tests: tests/test_dbox.py (DBOX_DRY=1).
main() {
B=${DBOX_BASE:-/var/tmp/casmi_base}; T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); RUNN=$1; COMP=$2
[ -n "$RUNN" ] && [ -n "$COMP" ] || { echo "usage: base_run.sh RUN COMP" >&2; exit 2; }
[[ "${CUDA_VISIBLE_DEVICES-}" =~ ^[0-2]$ ]] || { echo "base_run: CUDA_VISIBLE_DEVICES must be one GPU (run it as a job of tools/worker.sh)" >&2; exit 2; }
nb=$B/run/$RUNN/work/nb.ipynb; [ -f "$nb" ] && [ ! -L "$nb" ] || { echo "base_run: no notebook $nb" >&2; exit 2; }
M=(--mount "$COMP:/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra")
# 11-18 (H-495): BASE_ONLY=1 = the competition and BASE_EXTRA only, exactly the notebook's own dataset list
[[ "${BASE_ONLY-}" =~ ^1?$ ]] || { echo "base_run: BASE_ONLY is 1 or unset" >&2; exit 2; }
if [ -z "${BASE_ONLY-}" ]; then
# 11-18 (H-SWAP, PLAN.md): BASE_V4G names another directory of $B/in mounted as the v4g assets (a hard-link copy with one weight file replaced)
V4G=${BASE_V4G:-dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets}
[[ "$V4G" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$ ]] || { echo "base_run: bad BASE_V4G" >&2; exit 2; }
M+=(--mount "$V4G:/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets")
DEF="dmitriigluzdov__casmi26-fold-safe-fpnet dmitriigluzdov__casmi26-natural-product-knowledge-table dmitriigluzdov__casmi26-natural-product-panel-benchmark
     dmitriigluzdov__casmi26-pubchem-popularity-prior sanpier__casmi-spectrum-model-v1
     takumuhata__casmi26-extlib samartalwar__casmi-2026-spectral-library-massbankharmonized metric__rdkit-2026-3-3-wheel"
# 11-19 (H-NP2, PLAN.md): BASE_SUBST="orig=copy ..." mounts $B/in/copy (e.g. a spectral library without some structures) where orig goes
declare -A SUB=()
for p in ${BASE_SUBST-}; do
  o=${p%%=*}; c=${p#*=}
  [[ "$p" == *=* ]] && [[ "$c" != *=* ]] && [[ " $(echo $DEF) " == *" $o "* ]] && [[ "$c" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$ ]] || { echo "base_run: bad BASE_SUBST item $p" >&2; exit 2; }
  SUB[$o]=$c
done
for d in $DEF; do
  M+=(--mount "${SUB[$d]:-$d}:/kaggle/input/datasets/${d%%__*}/${d#*__}")
done
M+=(--mount "kernel__popwenman__casmi26-scorer-train-v80:/kaggle/input/notebooks/popwenman/casmi26-scorer-train-v80")
else
# 11-27 Trust CV v3 (PLAN.md): with BASE_ONLY=1, BASE_SUBST="orig=copy ..." replaces a BASE_EXTRA dataset or a kernel output
# (key kernel__owner__slug of BASE_KERNELS) by $B/in/copy, mounted where the original goes (the chain's scorers retrained without the CV queries)
declare -A SUB=()
OKK=" ${BASE_EXTRA-} $(for k in ${BASE_KERNELS-}; do printf 'kernel__%s ' "$k"; done)"
for p in ${BASE_SUBST-}; do
  o=${p%%=*}; c=${p#*=}
  [[ "$p" == *=* ]] && [[ "$c" != *=* ]] && [[ " $(echo $OKK) " == *" $o "* ]] && [[ "$c" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$ ]] || { echo "base_run: bad BASE_SUBST item $p" >&2; exit 2; }
  SUB[$o]=$c
done
fi
# 11-18 (user: compare with the 0.495 notebook): BASE_EXTRA = more owner__slug datasets, mounted where Kaggle mounts them;
# BASE_GPU2 = a second GPU (the notebook's FRIGID runs on CUDA device 1), never the worker's own
for d in ${BASE_EXTRA-}; do
  [[ "$d" =~ ^[A-Za-z0-9][A-Za-z0-9-]{0,49}__[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$ ]] && [[ "${d#*__}" != *__* ]] || { echo "base_run: bad BASE_EXTRA item $d" >&2; exit 2; }
  M+=(--mount "${SUB[$d]:-$d}:/kaggle/input/datasets/${d%%__*}/${d#*__}")
done
# 11-22 (H-498): BASE_KERNELS = owner__slug kernel outputs ($B/in/kernel__owner__slug), mounted where Kaggle mounts kernel_sources
for d in ${BASE_KERNELS-}; do
  [[ "$d" =~ ^[A-Za-z0-9][A-Za-z0-9-]{0,49}__[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$ ]] && [[ "${d#*__}" != *__* ]] || { echo "base_run: bad BASE_KERNELS item $d" >&2; exit 2; }
  M+=(--mount "${SUB[kernel__$d]:-kernel__$d}:/kaggle/input/notebooks/${d%%__*}/${d#*__}")
done
G=$CUDA_VISIBLE_DEVICES
if [ -n "${BASE_GPU2-}" ]; then
  [[ "$BASE_GPU2" =~ ^[0-2]$ ]] && [ "$BASE_GPU2" != "$G" ] || { echo "base_run: BASE_GPU2 must be 0, 1 or 2 and not the worker's GPU" >&2; exit 2; }
  G=$G,$BASE_GPU2
fi
RUNNER=${BASE_RUNNER:-dbox.sh}; [[ "$RUNNER" =~ ^(dbox|lbox)\.sh$ ]] || { echo "base_run: BASE_RUNNER is dbox.sh or lbox.sh" >&2; exit 2; }   # 11-24: lbox.sh on this machine
bash "$T/$RUNNER" run "$RUNN" --gpu "$G" --hours "${BASE_HOURS:-11}" "${M[@]}" -- \
  jupyter nbconvert --to notebook --execute nb.ipynb --output nb_out.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
}
main "$@"; exit $?
