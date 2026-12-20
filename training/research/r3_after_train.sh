#!/usr/bin/env bash
# Once the Round-3 student has finished training (TRAIN_DONE), decode the Benchmark-v2 test-half
# systems that are still missing, in two lanes next to the training chain's own exports and decodes.
# usage: r3_after_train.sh [system...]   (default: edda_l ours_lw t_duo_ol_ctx)
cd ~/danglish-asr
say() { echo "[$(date +%F' '%T)] $*"; }
SYS=${*:-edda_l ours_lw t_duo_ol_ctx}
say "waiting for models/lora/turbo_danglish_r3/TRAIN_DONE"
while [ ! -f models/lora/turbo_danglish_r3/TRAIN_DONE ]; do
  [ -f logs/r3/turbo_danglish_r3_CHAIN_FAILED ] && { say "training chain failed: not starting"; exit 1; }
  sleep 60
done
while pgrep -f '[t]rain_whisper_r3.py' > /dev/null; do sleep 10; done
say "training done: test-half lanes start ($SYS)"
research/r3_test_decode.sh $SYS >> logs/r3/test_decode_A.log 2>&1 &
sleep 20
research/r3_test_decode.sh $(echo $SYS | tr ' ' '\n' | tac | tr '\n' ' ') >> logs/r3/test_decode_B.log 2>&1 &
wait
n=0; for s in $SYS; do [ -f research/test_r3/$s/DONE ] && n=$((n + 1)); done
say "test-half lanes finished: $n of $(echo $SYS | wc -w) systems done"
[ $n = $(echo $SYS | wc -w) ] && date +%FT%T > logs/r3/TEST_DECODES_DONE || date +%FT%T > logs/r3/TEST_DECODES_FAILED
