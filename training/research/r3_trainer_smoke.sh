#!/usr/bin/env bash
# GPU smoke test of the Round-3 trainer: a few steps, one evaluation, checkpoint, resume,
# CPU merge/export, and a short decode with the exported model.
set -uo pipefail
cd ~/danglish-asr
source env.sh
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
BASE=models/exports/turbo_danglish_v2_soup85
OUT=models/_smoke/r3_trainer_smoke
EXP=models/_smoke/r3_trainer_smoke_export
rm -rf $OUT $EXP research/dev_r3_misc/_trainer_smoke
common="--base-model $BASE --train-manifest ${1:-data/r3/_datapath_test.jsonl} --val-manifest data/r3/val_final_r3.jsonl \
  --val-eval-manifest data/r3/val_eval_r3_600.jsonl --context-prompts data/r3/context_prompts.json \
  --output-dir $OUT --epochs 1 --eval-steps 6 --save-steps 3 --log-steps 1 --val-loss-max-samples 48 --mem-fraction 0.3"
echo "== [$(date +%T)] train 6 steps"
python -u scripts/train_whisper_r3.py $common --max-steps 6 || { echo "SMOKE FAIL: train"; exit 1; }
ls $OUT; rm -f $OUT/TRAIN_DONE
echo "== [$(date +%T)] resume to 9 steps"
python -u scripts/train_whisper_r3.py $common --max-steps 9 --resume || { echo "SMOKE FAIL: resume"; exit 1; }
echo "== [$(date +%T)] export (CPU)"
CUDA_VISIBLE_DEVICES="" python scripts/train_whisper_danglish.py --export-only --base-model $BASE \
   --lora-dir $OUT/best_lora --export-dir $EXP --post-soup-beta 0.85 || { echo "SMOKE FAIL: export"; exit 1; }
echo "== [$(date +%T)] decode with the export"
python scripts/ensemble_asr.py --manifest data/eval/eval_real_podcast_danglish.jsonl --limit 32 --out-dir research/dev_r3_misc/_trainer_smoke \
   --num-beams 1 --batch-size 16 --mem-fraction 0.2 --members r3=$EXP || { echo "SMOKE FAIL: decode"; exit 1; }
head -n 3 research/dev_r3_misc/_trainer_smoke/eval_real_podcast_danglish.jsonl | cut -c1-300
echo "== [$(date +%T)] TRAINER SMOKE OK"
