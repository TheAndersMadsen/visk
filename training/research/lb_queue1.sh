#!/usr/bin/env bash
# Queue 1: reproduction check + our two production candidates on the two open test sets.
set -uo pipefail
R="$HOME/danglish-asr/research"
E="$HOME/danglish-asr/models/exports"
cd "$R"
run() { ./lb_run.sh "$@" > "lb_logs/$1.log" 2>&1; echo "[$(date -Is)] $1 exit=$?" >> lb_logs/queue1.status; }
run repro_edda_v02       danish-foundation-models/edda-v0.2 danish-foundation-models/edda-v0.2 0.809 fleurs
run turbo_v2_whisper     "$E/turbo_danglish_v2_whisper" visk/turbo_danglish_v2_whisper 0.809 fleurs,ftspeech
run lv3_v1_whisper       "$E/lv3_danglish_v1_whisper"   visk/lv3_danglish_v1_whisper   1.543 fleurs,ftspeech
run turbo_v2_soup85      "$E/turbo_danglish_v2_soup85"  visk/turbo_danglish_v2_soup85  0.809 fleurs,ftspeech
run lv3_v1_soup85        "$E/lv3_danglish_v1_soup85"    visk/lv3_danglish_v1_soup85    1.543 fleurs,ftspeech
echo "[$(date -Is)] QUEUE1 DONE" >> lb_logs/queue1.status
