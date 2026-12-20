#!/usr/bin/env bash
# Label the podcast queue with the chosen teacher configuration. Resumable: every shard appends
# to its own file and skips the clips it already has.
# usage: r3_label.sh <config> [shards=2] [extra ensemble_asr args, e.g. --prompt-field ctx_prompt]
#        BEAMS / BS / MEMF override the decoding defaults; QUEUE (manifest, default the full queue) and
#        SUFFIX (appended to the shard file names, e.g. b) label a remainder with a new shard count.
set -u
cd ~/danglish-asr
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
c=${1:?config}; n=${2:-2}; shift; shift || true
args=$(research/r3_dev_compare.sh args "$c") || exit 2
L=logs/r3; O=data/r3/labels; Q=${QUEUE:-data/r3/label_queue.jsonl}; SUF=${SUFFIX:-}
mkdir -p $O $L
rm -f $L/LABEL_DONE $L/LABEL_FAILED
pids=()
for i in $(seq 0 $((n - 1))); do
  .venv/bin/python scripts/ensemble_asr.py --manifest $Q@da --out $O/podcast_${c}_s$i$SUF.jsonl \
     --shard $i/$n --num-beams ${BEAMS:-5} --batch-size ${BS:-16} --mem-fraction ${MEMF:-0.3} $args "$@" \
     >> $L/label_${c}_s$i$SUF.log 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait $p || rc=1; done
if [ $rc = 0 ]; then date +%FT%T > $L/LABEL_DONE; else date +%FT%T > $L/LABEL_FAILED; fi
exit $rc
