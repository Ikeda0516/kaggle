#!/bin/bash
# 11-29 H-TRIP (PLAN.md): one job = one new b1n-type CV set end to end, unattended (the 11/30-12/3 trip):
#   1. build it (exp/2026-11-28/build_b1n.py, B1N_TAG=SET, B1N_SEED=SEED; every existing CV answer excluded) unless it exists;
#   2. the 0.505 chain with the r6 arms (lane_multi.sh); if Engine 2 left molecules uncovered (the chain's "did not cover" assert),
#      make SETf without them (test/sample filtered, train hard-linked, libraries of SET) and run the 0.505 chain again on SETf;
#   3. the 0.509 chain with the r2 arms (lane_multi509.sh) on the same set; 4. post_arms.sh after each (scores + oof/auto_report.md).
# usage (a worker job on DL-BoxII): bash exp/2026-11-29/set_pipeline.sh SET SEED      e.g. set_pipeline.sh b1n3 2
set -u; S=$1; SEED=$2; cd "${CASMI_REPO:-$HOME/casmi}" || exit 1
[[ "$S" =~ ^b1n[0-9]+$ ]] && [[ "$SEED" =~ ^[0-9]+$ ]] || { echo "set_pipeline: usage SET(b1nN) SEED" >&2; exit 2; }
R=/var/tmp/casmi_base/run; I=/var/tmp/casmi_base/in; C=$HOME/kg/casmi/work/chain; PYP=$HOME/casmi/pylib:$HOME/casmi/exp/2026-11-19:$HOME/casmi/exp/2026-11-25
# 11-30: one chain run; once more when a GPU stage ran out of its time budget (another job was on the GPU: b1n7, b1n9f), never for
# another reason. The exit code stays unused as before (three failed x-jobs in an hour would pause the feeding).   lane SCRIPT SET ARMS TAG
lane() {
  bash "$1" "$2" "$3" "$4"
  [ ! -f "$C/ma/sub_$4_base_$2.csv" ] && grep -qsF '"status": "budget"' "$R/ma_$4_$2/work/submission_pipeline.log" || return 0
  echo "set_pipeline: $4 $2: a GPU stage ran out of time; once more"
  bash "$1" "$2" "$3" "$4"; return 0
}
if [ ! -f $C/ans_$S.parquet ] || [ ! -f $I/${S}_comp/test.parquet ]; then
  # one build at a time (each build excludes every existing CV answer, so two concurrent builds could pick the same structures)
  ( flock -w 7200 9 || exit 3; B1N_TAG=$S B1N_SEED=$SEED PYTHONPATH=$PYP $PY exp/2026-11-28/build_b1n.py ) 9> jobq/.build_b1n.lock || { echo "set_pipeline: build failed"; exit 3; }
fi
lane exp/2026-11-24/lane_multi.sh $S exp/2026-11-28/ma505_r6.tsv ma5; T=$S
if [ ! -f $C/ma/sub_ma5_base_$S.csv ]; then
  W=/var/tmp/casmi_base/run/ma_ma5_$S/work
  [ -f "$W/eng_lists.json" ] || { echo "set_pipeline: the 0.505 chain failed without Engine 2 lists"; exit 4; }
  PYTHONPATH=$PYP $PY - "$S" "$W" <<'PYEOF' || exit 5
import json, os, sys, pandas as pd
S, W = sys.argv[1:3]; I = "/var/tmp/casmi_base/in"; C = os.path.expanduser("~/kg/casmi/work/chain"); F = S + "f"
got = set(map(str, json.load(open(f"{W}/eng_lists.json")).keys())); t = pd.read_parquet(f"{I}/{S}_comp/test.parquet")
bad = sorted(set(t.molecule_id.astype(str)) - got); print("set_pipeline: uncovered", len(bad), bad[:10])
assert 0 < len(bad) <= 25, "nothing (or too much) to drop"
os.makedirs(f"{I}/{F}_comp", exist_ok=True)
if not os.path.exists(f"{I}/{F}_comp/train.parquet"): os.link(f"{I}/{S}_comp/train.parquet", f"{I}/{F}_comp/train.parquet")
t[~t.molecule_id.astype(str).isin(bad)].to_parquet(f"{I}/{F}_comp/test.parquet", index=False)
s = pd.read_csv(f"{I}/{S}_comp/sample_submission.csv"); s[~s.iloc[:, 0].astype(str).isin(bad)].to_csv(f"{I}/{F}_comp/sample_submission.csv", index=False)
a = pd.read_parquet(f"{C}/ans_{S}.parquet"); a[~a.molecule_id.astype(str).isin(bad)].to_parquet(f"{C}/ans_{F}.parquet", index=False)
PYEOF
  T=${S}f; lane exp/2026-11-24/lane_multi.sh $T exp/2026-11-28/ma505_r6.tsv ma5
fi
bash exp/2026-11-28/post_arms.sh ma5 $T
lane exp/2026-11-28/lane_multi509.sh $T exp/2026-11-28/ma509_r2.tsv ma509; bash exp/2026-11-28/post_arms.sh ma509 $T
# disk (the trip's guard 160 GB on /var/tmp): the run directories (evidence already copied by post_arms) and the set's train copy go;
# the answers, the arm submissions and the scores stay, so the set can be rebuilt with the same seed
for d in /var/tmp/casmi_base/run/ma_ma5_$S /var/tmp/casmi_base/run/ma_ma5_$T /var/tmp/casmi_base/run/ma_ma509_$T; do [ -d "$d" ] && { chmod -R u+rwX "$d"; rm -rf --one-file-system "$d"; echo "removed $d" >> logs/cleanup_trip_sets.txt; }; done
rm -f $I/${S}_comp/train.parquet $I/${S}f_comp/train.parquet && echo "removed $I/${S}_comp/train.parquet (and the f link)" >> logs/cleanup_trip_sets.txt
echo "set_pipeline $S done as $T"
