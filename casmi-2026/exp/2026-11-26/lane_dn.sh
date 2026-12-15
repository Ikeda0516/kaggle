#!/bin/bash
# 11-26 H-DREAMSNET (PLAN.md): local A5000. DreaMS embeddings (box) of the 4 CV query sets and the full train, library pooled with
# every CV answer structure removed, then the 0.505 chain's 25 reranked per set. usage: bash exp/2026-11-26/lane_dn.sh [GPU]
set -u; cd /mnt/c/Users/xlq/large/kg/casmi || exit 1
G=${1:-0}; B=/home/yuma/kg/casmi/casmi_base/in; C=/home/yuma/kg/casmi/work/chain; W=/home/yuma/kg/casmi/work/dreams
echo "$(date '+%m-%d %H:%M') START dn"
for S in cv2a cv2b np2b2f np3; do
  [ -f $W/q_$S/emb.npy ] || bash tools/dreams_box.sh $G $B/${S}_comp/test.parquet $W/q_$S molecule_id,ionization_mode --workers 4 --batch 256 || exit 1
done
[ -f $W/train/emb.npy ] && [ -f $W/train/meta.json ] || bash tools/dreams_box.sh $G $B/comp_full/train.parquet $W/train inchikey14,ionization_mode,normalized_smiles --workers 4 --batch 256 --chunk 100000 || exit 1
tools/dock.sh run python tools/dreamsnet.py lib --emb $W/train --exclude $C/ans_cv2a.parquet,$C/ans_cv2b.parquet,$C/ans_np2b.parquet,$C/ans_np2b2.parquet,$C/ans_np3.parquet --out $W/lib || exit 1
for S in cv2a cv2b np2b2f np3; do
  A=$S; [ "$S" = np2b2f ] && A=np2b2
  tools/dock.sh run python tools/dreamsnet.py score --lib $W/lib --emb $W/q_$S --sub $C/sub_505_$S.csv --answers $C/ans_$A.parquet --tag 505_$S --tmp $W/tmp || exit 1
done
echo "$(date '+%m-%d %H:%M') END dn rc=0"
