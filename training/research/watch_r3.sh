#!/usr/bin/env bash
# watch_r3.sh [seconds=7000]: exit when a Round-3 chain marker appears (label/data/train done or failed),
# when a new Traceback shows up in a label or training log, or after the time limit. Prints a short report.
cd ~/danglish-asr
end=$(( $(date +%s) + ${1:-7000} ))
tb() { cat logs/r3/label_t_duo_ol_ctx_s*b.log logs/r3/train_turbo_danglish_r3.log 2>/dev/null | grep -c "^Traceback"; }
t0=$(tb)
why="time limit"
marks() { ls logs/r3/LABEL_DONE logs/r3/LABEL_FAILED logs/r3/DATA_DONE logs/r3/DATA_FAILED logs/r3/turbo_danglish_r3_CHAIN_DONE logs/r3/turbo_danglish_r3_CHAIN_FAILED 2>/dev/null | tr '\n' ' '; }
m0=$(marks)
while [ $(date +%s) -lt $end ]; do
  m=$(marks)
  if [ "$m" != "$m0" ]; then why="markers now: $m"; break; fi
  if [ "$(tb)" -gt "$t0" ]; then why="new Traceback in a label/train log"; break; fi
  sleep 60
done
echo "woke: $why at $(date +%H:%M)"
for i in 0 1 2; do f=data/r3/labels/podcast_t_duo_ol_ctx_s${i}b.jsonl; [ -f $f ] && echo "s${i}b $(wc -l < $f)"; done
echo "label workers: $(pgrep -fc 'scripts/ensemble_asr.py --manifest data/r3/label_queue_rest')"
tail -4 logs/r3/data_chain3.log
tail -c 600 logs/r3/train_turbo_danglish_r3.log 2>/dev/null | tr '\r' '\n' | tail -3
grep MemAvailable /proc/meminfo
