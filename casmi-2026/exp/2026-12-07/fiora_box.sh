#!/bin/bash
# 12-07 H-ISO: FIORA-OS cosines for one CV set in the box (exp/2026-12-07/fiora_run.py). usage: fiora_box.sh SET GPU
# 12-16: copied from DL-BoxII, where it was the only copy (the old folder names: RENAMES.tsv).
s=$1; g=$2; B=/var/tmp/casmi_base; N=fiora_$s; W=$B/run/$N/work
mkdir -p $W && cp ~/casmi/exp/2026-12-07/fiora_run.py $W/
cd ~/casmi && DBOX_ENV=env_all OMP_NUM_THREADS=6 bash tools/dbox.sh run $N --gpu $g --hours 3 --mount fiora_os:/kaggle/input/fiora_os --mount n523_lists:/kaggle/input/lists --mount ${s}_comp:/kaggle/input/comp -- env PYTHONPATH=/kaggle/input/fiora_os/site:/kaggle/input/fiora_os/code/BAMeScience-fiora-21dc75b python /kaggle/working/fiora_run.py /kaggle/input/lists/$s.csv /kaggle/input/comp/test.parquet /kaggle/working/fiora_$s.json 2>&1 | grep -v Warning | tail -5
mkdir -p ~/kg/casmi/work/fiora
/usr/bin/python3 -I tools/dbox_export.py $W fiora_$s.json ~/kg/casmi/work/fiora/fiora_$s.json && echo "exported $s"
