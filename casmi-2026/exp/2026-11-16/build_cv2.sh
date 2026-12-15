#!/bin/bash
# 11-16 H-BASE2 (PLAN.md): the two CV competition directories with half of A blinded (tools/cvtest.py --a_blind), built here one at a time
# (the train copy is 4 GB; the local disk is small), sent to DL-BoxII's /var/tmp/casmi_base/in/<name>_comp, the local train copy removed, and
# the pipeline runs queued (jobq, DL-BoxII).   usage: bash exp/2026-11-16/build_cv2.sh
R=/mnt/c/Users/xlq/large/kg/casmi; W=/home/yuma/kg/casmi/work/cv; cd $R || exit 1
for h in 0 1; do
  n=cv2$( [ $h = 0 ] && echo a || echo b ); out=$W/${n}_comp
  bash tools/dock.sh run python tools/cvtest.py build --out $out --answers $W/cvtest_${n}_answers.parquet --n_c2 0 --n_c3 100 --seed 0 --a_blind $h || exit 1
  rsync -a --timeout=600 -e "ssh -o ConnectTimeout=15" $out/ dlbox:/var/tmp/casmi_base/in/${n}_comp/ < /dev/null || exit 1
  ssh -o ConnectTimeout=15 dlbox "mkdir -p /var/tmp/casmi_base/run/$n/work && cp /var/tmp/casmi_base/run/cv1b/work/nb.ipynb /var/tmp/casmi_base/run/$n/work/nb.ipynb && ls -la /var/tmp/casmi_base/in/${n}_comp | tail -3" < /dev/null || exit 1
  rm -f $W/${n}_comp/train.parquet; echo "$(date '+%m-%d %H:%M') removed the local copy $W/${n}_comp/train.parquet (it is on DL-BoxII)" >> logs/cleanup_1116.txt
  printf '#!/bin/bash\n# CASMI job base_%s (session 11-16 22:25; H-BASE2: the public pipeline on the CV set with half %s of A blinded)\n# machine: dlbox\n# timeout: 43200\nset -o pipefail\nBASE_HOURS=11 bash tools/base_run.sh %s %s_comp\n' $n $h $n $n > /tmp/claude-1000/-mnt-c-Users-xlq-large-kg-casmi/e22ae7df-be97-4b10-848c-3b8f3f55674f/scratchpad/0000_base_$n.sh
  scp -q -o ConnectTimeout=15 /tmp/claude-1000/-mnt-c-Users-xlq-large-kg-casmi/e22ae7df-be97-4b10-848c-3b8f3f55674f/scratchpad/0000_base_$n.sh dlbox:casmi/jobq/pending/.0000_base_$n.sh.tmp < /dev/null && ssh -o ConnectTimeout=15 dlbox "mv ~/casmi/jobq/pending/.0000_base_$n.sh.tmp ~/casmi/jobq/pending/0000_base_$n.sh" < /dev/null || exit 1
  echo "QUEUED $n $(date '+%m-%d %H:%M')"
done
echo CV2_BUILD_DONE
