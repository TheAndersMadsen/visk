#!/usr/bin/env bash
# Round-3 data chain, unattended:
#   1. label the podcast queue with the chosen teacher (r3_label.sh, resumable shards)
#   2. style-transfer the human Danish references (waits for the Danish window decode)
#   3. mine frequent unknown terms in the new labels (review list only)
#   4. assemble data/r3/train_r3.jsonl
#   5. with TRAIN=1: start the training chain (r3_train_chain.sh) on top of turbo_danglish_v2_soup85
# usage: r3_data_chain.sh <teacher config> [label shards=2]     (BEAMS / BS / MEMF pass through)
set -uo pipefail
cd ~/danglish-asr
T=${1:?teacher config}; N=${2:-2}
L=logs/r3
rm -f $L/DATA_DONE $L/DATA_FAILED
fail() { echo "[$(date +%T)] DATA CHAIN FAILED: $*"; date +%FT%T > $L/DATA_FAILED; exit 1; }
echo "[$(date +%T)] label with $T ($N shards)"
research/r3_label.sh "$T" "$N" || fail "label"
echo "[$(date +%T)] labels done; waiting for the Danish window decode"
while [ ! -f $L/GO_DANISH_HYPS_DONE ]; do sleep 60; done
echo "[$(date +%T)] style transfer"
research/lbvenv/bin/python scripts/r3_style_transfer.py \
   --refs data/r3/danish_supervised.jsonl data/r3/danish_supervised_extra.jsonl \
   --windows data/r3/danish_windows.jsonl --hyps data/r3/danish_hyps.jsonl \
   --out data/r3/danish_supervised_styled.jsonl > $L/style.log 2>&1 || fail "style transfer"
LABELS=$(ls data/r3/labels/podcast_${T}_s*.jsonl)
echo "[$(date +%T)] term mining (report only)"
research/lbvenv/bin/python scripts/r3_mine_terms.py --labels $LABELS --out research/r3_terms_${T}.txt > $L/mine_terms.log 2>&1 \
   || echo "term mining failed (report only)"
echo "[$(date +%T)] assemble"
research/lbvenv/bin/python scripts/r3_assemble.py --podcast-labels $LABELS --danish data/r3/danish_supervised_styled.jsonl \
   --w-read-aloud 0.6 --w-ftspeech 0.6 --out data/r3/train_r3.jsonl > $L/assemble.log 2>&1 || fail "assemble"
date +%FT%T > $L/DATA_DONE
echo "[$(date +%T)] DATA DONE"
if [ "${TRAIN:-0}" = 1 ]; then
  echo "[$(date +%T)] start training chain"
  research/r3_train_chain.sh turbo_danglish_r3 models/exports/turbo_danglish_v2_soup85
fi
