#!/usr/bin/env bash
# Whisper-Mode adapter (encoder LoRA + WiSE sweep) on top of a Round-3 export; the same recipe
# as logs/run_whisper_mode_turbo.sh, with the base model and the output name as arguments.
# usage: r3_whisper_mode.sh <base export name> <new model name>
set -euo pipefail
source ~/danglish-asr/env.sh
unset CUDA_VISIBLE_DEVICES
R=~/danglish-asr
BASE="$R/models/exports/${1:?base export name}"
NAME="${2:?new model name}"
LORA_OUT="$R/models/lora/${NAME}_lora"
EXPORT_HF="$R/models/exports/$NAME"
GGML_OUT="$R/models/ggml/$NAME"
L="$R/logs/r3"
test -s "$BASE/model.safetensors"
for d in "$LORA_OUT" "$EXPORT_HF" "$GGML_OUT"; do
  [ -e "$d" ] && { echo "refusing to overwrite $d"; exit 1; }
done
mkdir -p "$GGML_OUT" "$L"
rm -f "$L/${NAME}_WM_DONE" "$L/${NAME}_WM_FAILED"
trap 'date +%FT%T > "$L/${NAME}_WM_FAILED"' ERR
echo "=== [$(date +%FT%T)] START whisper mode: $NAME on $1 ==="
"$R/.venv/bin/python" -u "$R/scripts/train_whisper_mode_lora.py" \
  --base-model "$BASE" --output-dir "$LORA_OUT" --export-dir "$EXPORT_HF" --ggml-out-dir "$GGML_OUT" \
  --timestamp-mode mixed --ts-prob 0.55 \
  --encoder-lora-r 32 --encoder-lora-alpha 64 --decoder-lora-r 0 \
  --whisper-ratio 0.15 --f0-mask-prob 0.30 --freq-weighted-specaug --gain-jitter-db 4.0 \
  --distill-lambda 0.2 --wise-sweep 0.65,0.75,0.85,1.0 --max-normal-wer-regress 0.002 \
  --no-gradient-checkpointing --compile-encoder \
  --batch-size 8 --grad-accum 4 --eval-batch-size 16 --epochs 2.0 --lr 4e-5 \
  --eval-steps 300 --log-steps 20 \
  --export-ggml --quantize q8_0,q5_0
ls -lh "$EXPORT_HF/model.safetensors" "$GGML_OUT"/*.bin
sha256sum "$EXPORT_HF/model.safetensors" "$GGML_OUT"/*.bin > "$LORA_OUT/checksums.sha256"
date +%FT%T > "$L/${NAME}_WM_DONE"
echo "=== [$(date +%FT%T)] WHISPER MODE DONE: $NAME ==="
