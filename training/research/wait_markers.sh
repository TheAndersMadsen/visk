#!/usr/bin/env bash
# Wait until one of the given marker files appears that did not exist at start; print which.
cd ~/danglish-asr
declare -A seen
for m in "$@"; do [ -e "$m" ] && seen[$m]=1; done
while true; do
  for m in "$@"; do
    if [ -e "$m" ] && [ -z "${seen[$m]:-}" ]; then
      echo "[$(date +%H:%M:%S)] NEW MARKER: $m  ($(head -c 200 "$m"))"
      grep MemAvailable /proc/meminfo
      exit 0
    fi
  done
  sleep 20
done
