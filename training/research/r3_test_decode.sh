#!/usr/bin/env bash
# Decode the Benchmark-v2 test half (data/r3/test_only/bench_v2_clips.jsonl, 739 clips) with the
# reference systems, only while no training needs the GPU:
#   research/test_r3/<system>/bench_v2_clips.jsonl (+ DONE), log research/test_r3/<system>.log
# Several lanes may run the same list: each system is claimed (research/test_r3/.claim_<system>).
# Waits until at most MAX_LABEL_WORKERS (default 1) label workers remain. Stops, killing the decode in
# progress and removing its partial output, when a trainer runs or the data chain has finished
# (DATA_DONE) and training has not (no TRAIN_DONE yet). Systems with DONE are skipped on a rerun.
# usage: r3_test_decode.sh <system>...   systems: r3_dev_compare.sh configs, hviske (v6 + v5.3), hviske_ft
set -u
cd ~/danglish-asr
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=data/r3/test_only/bench_v2_clips.jsonl
D=research/test_r3
W=research/dev_r3_misc
mkdir -p $D
say() { echo "[$(date +%F' '%T)] $*"; }
busy() {   # GPU trainers only (the chain's CPU exports run train_whisper_danglish.py and may overlap)
  pgrep -f '[t]rain_whisper_r3.py|[t]rain_whisper_mode' > /dev/null && return 0
  [ -f logs/r3/DATA_DONE ] && [ ! -f models/lora/turbo_danglish_r3/TRAIN_DONE ] \
     && [ ! -f logs/r3/turbo_danglish_r3_CHAIN_FAILED ] && return 0
  return 1
}
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "$c"; done; kill -TERM "$1" 2> /dev/null; }
outputs() { case $1 in hviske) echo "$D/hviske_v6 $D/hviske_v5_3 $W/hviske_test" ;;
                       hviske_ft) echo "$D/hviske_v6_ft $W/hviske_ft_test" ;; *) echo "$D/$1" ;; esac; }
done_markers() { case $1 in hviske) echo "$D/hviske_v6/DONE $D/hviske_v5_3/DONE" ;;
                            hviske_ft) echo "$D/hviske_v6_ft/DONE" ;; *) echo "$D/$1/DONE" ;; esac; }
is_done() { local m; for m in $(done_markers "$1"); do [ -f "$m" ] || return 1; done; return 0; }

while [ "$(pgrep -fc 'scripts/ensemble_asr.py --manifest data/r3/label_queue_rest')" -gt "${MAX_LABEL_WORKERS:-1}" ]; do
  sleep 30
done
say "start (label workers: $(pgrep -fc 'scripts/ensemble_asr.py --manifest data/r3/label_queue_rest'))"
for s in "$@"; do
  is_done "$s" && { say "skip $s (done)"; continue; }
  mkdir "$D/.claim_$s" 2> /dev/null || { say "skip $s (claimed by another lane)"; continue; }
  if busy; then rmdir "$D/.claim_$s"; say "GPU reserved for training: stop before $s"; exit 3; fi
  rm -rf $(outputs "$s")
  case $s in
    hviske)    cmd=(.venv/bin/python -u scripts/r3_hviske_decode.py --manifests $T --out-root $D --work $W/hviske_test) ;;
    hviske_ft) cmd=(.venv/bin/python -u scripts/r3_hviske_ft_decode.py --manifests $T --out-root $D --work $W/hviske_ft_test) ;;
    *) args=$(research/r3_dev_compare.sh args "$s") || { rmdir "$D/.claim_$s"; say "unknown system $s"; continue; }
       mkdir -p $D/$s
       cmd=(.venv/bin/python -u scripts/ensemble_asr.py --manifest $T --out-dir $D/$s --num-beams 5 --batch-size 16
            --mem-fraction 0.2 $args) ;;
  esac
  say "decode $s"
  t0=$(date +%s)
  "${cmd[@]}" >> $D/$s.log 2>&1 &
  pid=$!
  stopped=0
  while kill -0 $pid 2> /dev/null; do
    if busy; then
      kill_tree $pid; sleep 10; kill -KILL $pid 2> /dev/null; pkill -KILL -P $pid 2> /dev/null
      stopped=1; break
    fi
    sleep 10
  done
  wait $pid; rc=$?
  if [ $stopped = 1 ]; then
    rm -rf $(outputs "$s"); rmdir "$D/.claim_$s"
    say "stopped $s after $(( $(date +%s) - t0 ))s: GPU reserved for training"; exit 3
  fi
  if [ $rc = 0 ]; then
    case $s in hviske|hviske_ft) ;; *) touch $D/$s/DONE ;; esac
    if is_done "$s"; then say "done $s in $(( $(date +%s) - t0 ))s"
    else say "FAILED $s: finished without all outputs"; fi
  else
    say "FAILED $s (rc=$rc)"; tail -n 8 $D/$s.log
  fi
  rmdir "$D/.claim_$s"
done
say "lane finished"
