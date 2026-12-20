#!/usr/bin/env bash
# Score models with the public Open Danish ASR Leaderboard harness (exact published
# decoding + normalisation). Usage:
#   lb_run.sh <tag> <model-ref> <model-id> <params-b> <datasets> [extra args...]
# Results: research/lb_results/<tag>/, raw outputs: research/lb_outputs/<tag>/
set -euo pipefail
ROOT="$HOME/danglish-asr/research"
cd "$ROOT"
tag="$1"; model="$2"; model_id="$3"; params="$4"; datasets="$5"; shift 5
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset MATTERMOST_WEBHOOK_URL
mkdir -p "lb_results/$tag" "lb_outputs/$tag" lb_logs
echo "[$(date -Is)] START $tag datasets=$datasets"
"$ROOT/lbvenv/bin/danish-asr-eval" \
  --model "$model" --model-id "$model_id" --backend transformers \
  --params-b "$params" --device cuda \
  --datasets "$datasets" \
  --audio-cache-dir "$ROOT/lb_audio_cache" \
  --out-dir "$ROOT/lb_results/$tag" --outputs-dir "$ROOT/lb_outputs/$tag" \
  "$@"
echo "[$(date -Is)] DONE $tag"
