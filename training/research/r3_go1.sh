#!/usr/bin/env bash
# First GPU wave of Round 3 (after the ensemble smoke test has passed):
#   A  single systems on dev sets + Benchmark v2
#   B  Hviske v6 / v5.3 (stock) and our Hviske-v6 fine-tune on the same clips, then the teacher candidates
#   D  trainer smoke test, then C: decode the Danish windows for style transfer
cd ~/danglish-asr
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
L=logs/r3
export BENCH=data/r3/dev_only/bench_v2_clips.jsonl   # the test half is decoded later, into the same files
DEV="data/eval/eval_fleurs_da.jsonl data/eval/eval_cv17_da.jsonl data/eval/eval_coral_conv.jsonl data/eval/eval_hard_danglish.jsonl data/eval/eval_real_podcast_danglish.jsonl data/eval/eval_fleurs_en.jsonl"
( research/r3_dev_compare.sh singles > $L/go_singles.log 2>&1; date +%FT%T > $L/GO_SINGLES_DONE ) &
( python3 scripts/r3_hviske_decode.py --manifests $DEV $BENCH > $L/go_hviske.log 2>&1
  .venv/bin/python scripts/r3_hviske_ft_decode.py --manifests $DEV $BENCH > $L/go_hviske_ft.log 2>&1
  research/r3_dev_compare.sh teachers > $L/go_teachers.log 2>&1; date +%FT%T > $L/GO_TEACHERS_DONE ) &
( research/r3_trainer_smoke.sh > $L/go_trainer_smoke.log 2>&1
  .venv/bin/python scripts/ensemble_asr.py --members ours=models/exports/turbo_danglish_v2_soup85 \
     --manifest data/r3/danish_windows.jsonl@da --out data/r3/danish_hyps.jsonl --num-beams 1 --batch-size 32 \
     --mem-fraction 0.2 > $L/danish_hyps.log 2>&1; date +%FT%T > $L/GO_DANISH_HYPS_DONE ) &
wait
date +%FT%T > $L/GO1_DONE
