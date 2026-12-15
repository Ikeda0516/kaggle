#!/bin/bash
# H-TOOLING Phase 3 (11-29): one jobq line for a Hydra run, with the machine's Python ($PY from tools/worker.sh / gside.sh; python3 here).
#   e.g. in jobq/backlog.tsv:  ct_evx_s2 <TAB> dlbox <TAB> bash tools/hrun.sh model=contrast data=evx eval=ct_decomp seed=2
# Configurations: conf/ ; outputs: /home/yuma/kg/casmi/work/hydra ; records: MLflow here, oof/mlflow_pending on DL-BoxII.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH} CASMI_REPO=${CASMI_REPO:-$PWD} PYTHONDONTWRITEBYTECODE=1
exec "${PY:-python3}" src/casmi/run.py "$@"
