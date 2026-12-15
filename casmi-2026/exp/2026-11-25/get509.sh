#!/bin/bash
# 11-25 H-509 (PLAN.md): the 4 inputs of the 0.509 public notebook that the box lacks: download the zips here (never opened here),
# copy them to DL-BoxII's $B/zip/<owner>__<slug>/ and unpack there in the box (tools/dbox.sh unzip). The local mirror gets the unpacked copy.
set -eu; Z=/home/yuma/kg/casmi/data/zip509; mkdir -p $Z; cd /mnt/c/Users/xlq/large/kg/casmi
for d in bgunshui/casmi26-scorer-v2-model ishankarnick/casmi-scorer-x1full ishankarnick/casmi26-vt0 ishankarnick/casmi26-vtlp; do
  n=${d/\//__}; mkdir -p $Z/$n; bash tools/dock.sh run kaggle datasets download -d $d -p $Z/$n 2>&1 | grep -v Warning | tail -1
  ssh dlbox "mkdir -p /var/tmp/casmi_base/zip/$n"; rsync -a $Z/$n/ dlbox:/var/tmp/casmi_base/zip/$n/
  ssh dlbox "cd ~/casmi && bash tools/dbox.sh unzip $n" 2>&1 | tail -1
done
echo DONE509
