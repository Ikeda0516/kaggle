#!/bin/bash
# 11-24 H-MSGPT: inside tools/gbox.sh (cwd /out/work): MIST cache -> MS-GPT query -> rank, for each input set /out/inp/<name>/test
set -e
export PYTHONPATH=/deps:/out/work/src:/home/yuma/.local/lib/python3.13/site-packages PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd /out/work
read TLO THI < <(python -c "import json;b=json.load(open('density_calibration/mist_official/canonical_band.json'))['benchmarks']['nplib1'];print(b['threshold_low'],b['threshold_high'])")
CFG=checkpoints/posterior_aligned_adapters/ms_gpt_mlm/mist_official/nplib1
for N in "$@"; do
  C=/out/cache_$N; O=/out/res_$N; rm -rf $C $O; mkdir -p $C $O
  python scripts/build_posterior_cache.py --benchmark nplib1 --split test --spectrum_parquet /out/inp/$N/test --cache_dir $C \
    --mist_variant mist_official --mist_checkpoint checkpoints/mist/mist_official/mist_nplib1.pt --max_peaks 10 --shard_idx 0 --n_shards 1 --gpu 0 --batch_size 32 > $O/cache.log 2>&1
  python scripts/merge_posterior_cache.py --cache_dir $C --benchmark nplib1 --split test --n_shards 1 --cleanup >> $O/cache.log 2>&1
  NS=$(python -c "import pyarrow.parquet as pq;print(pq.read_metadata('$C/nplib1/meta_real_test.parquet').num_rows)")
  python scripts/query_mlm.py --cache_dir $C --benchmark nplib1 --split test --inference_config $CFG/inference_config.json --adapter_checkpoint $CFG \
    --threshold_low $TLO --threshold_high $THI --batch_size 8 --start_idx 0 --end_idx $NS --output $O/post.jsonl > $O/query.log 2>&1
  python scripts/rank_candidates.py --candidates_jsonl $O/post.jsonl --cache_dir $C --benchmark nplib1 --split test --threshold_low $TLO --threshold_high $THI \
    --num_workers 8 --num_reference_queries 20 --output_jsonl $O/ranked.jsonl > $O/rank.log 2>&1
  echo "done $N $NS"
done
