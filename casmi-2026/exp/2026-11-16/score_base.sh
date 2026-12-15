#!/bin/bash
# 11-16 H-BASE (PLAN.md): take the public pipeline's outputs out of the box's work directory on DL-BoxII (one file at a time through
# tools/dbox_export.py: regular files only, size caps), bring them here (/home/yuma/kg/casmi/work/base/<RUN>/, small) and score every stage's
# submission against the CV answers (tools/cvtest.py score) -> oof/base_<RUN>_<stage>.parquet and one summary line per stage.
# usage: bash exp/2026-11-16/score_base.sh RUN ANSWERS      e.g. cv1 /home/yuma/kg/casmi/work/cv/cvtest_cv1_answers.parquet
RUN=$1; ANS=$2; R=/mnt/c/Users/xlq/large/kg/casmi; L=/home/yuma/kg/casmi/work/base/$RUN; mkdir -p "$L"
SUBS="${EXTRA_SUBS:-} submission.csv submission_baseline0465.csv submission_control_V2.csv submission_before_mass_lead.csv submission_pre_n1c.csv submission_pre_apex_extlib.csv variants/submission_V0.csv variants/submission_V1.csv variants/submission_V2.csv variants/submission_V3.csv variants/submission_V4.csv variants/submission_CUSTOM.csv"
DATA="frozen_candidate_evidence.parquet neural_candidate_features.parquet neural_public.parquet neural_ours.parquet outsider_neural_features.parquet e004_candidate_inputs.json"
ssh -o ConnectTimeout=15 dlbox "mkdir -p ~/casmi/base_out/$RUN && cd ~/casmi/base_out/$RUN && for f in $SUBS $DATA; do python3 -I ~/casmi/tools/dbox_export.py /var/tmp/casmi_base/run/$RUN/work \$f \$(echo \$f | tr / _) --max_mb 600 2>&1 | tail -1; done" < /dev/null
rsync -a --timeout=120 -e "ssh -o ConnectTimeout=15" dlbox:casmi/base_out/$RUN/ "$L/" < /dev/null
cd $R; for f in $SUBS; do n=$(echo $f | tr / _); [ -f "$L/$n" ] || continue; s=${n%.csv}; s=${s#submission_}; [ "$s" = submission ] && s=final
  echo -n "$s: "; bash tools/dock.sh run python tools/cvtest.py score --sub "$L/$n" --answers "$ANS" --out oof/base_${RUN}_$s.parquet 2>&1 | tail -1; done
