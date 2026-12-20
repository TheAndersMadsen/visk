#!/usr/bin/env bash
# wait_all.sh [-t hours] <file>... : exit 0 once every listed file exists (paths relative to ~/danglish-asr).
# Also exits (code 3) if any *_FAILED marker appears in logs/r3 after the start, or (code 1) on timeout.
cd ~/danglish-asr
max_h=8; if [ "${1:-}" = "-t" ]; then max_h=$2; shift 2; fi
start=$(date +%s); deadline=$(( start + max_h*3600 ))
before=$(ls logs/r3/*FAILED* 2>/dev/null | sort)
fails0=$(cat logs/r3/go_*.log 2>/dev/null | grep -c "\[FAIL")
while :; do
  missing=0; for f in "$@"; do [ -e "$f" ] || missing=$((missing+1)); done
  if [ $missing -eq 0 ]; then echo "all present at $(date +%H:%M:%S)"; exit 0; fi
  now_failed=$(ls logs/r3/*FAILED* 2>/dev/null | sort)
  if [ "$now_failed" != "$before" ]; then echo "new failure marker: $(comm -13 <(echo "$before") <(echo "$now_failed"))"; exit 3; fi
  fails=$(cat logs/r3/go_*.log 2>/dev/null | grep -c "\[FAIL")
  if [ "$fails" -gt "$fails0" ]; then echo "decode failure:"; grep -h "\[FAIL" logs/r3/go_*.log | tail -3; exit 3; fi
  [ $(date +%s) -ge $deadline ] && { echo "timeout; still missing $missing"; exit 1; }
  sleep 30
done
