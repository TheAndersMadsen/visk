#!/usr/bin/env bash
# Round-3 student: train -> merged export + WiSE-FT soups (HF + GGML) -> decode dev sets and
# Benchmark v2 with every export (beam 5 and greedy) -> scores. Resumable; markers in logs/r3/.
# usage: r3_train_chain.sh <name> <base-export-dir> [extra trainer args...]
set -uo pipefail
cd ~/danglish-asr
source env.sh
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
NAME=${1:?name}; BASE=${2:?base model dir}; shift 2
LORA=models/lora/$NAME
L=logs/r3; D=research/dev_r3
DEV="data/eval/eval_fleurs_da.jsonl data/eval/eval_cv17_da.jsonl data/eval/eval_coral_conv.jsonl data/eval/eval_hard_danglish.jsonl data/eval/eval_real_podcast_danglish.jsonl data/eval/eval_fleurs_en.jsonl"
BENCH="data/r3/bench_v2_clips.jsonl"
mkdir -p $L $D
say() { echo "[$(date +%FT%T)] $*"; }
fail() { say "FAILED: $*" | tee $L/${NAME}_CHAIN_FAILED; exit 1; }
rm -f $L/${NAME}_CHAIN_FAILED $L/${NAME}_CHAIN_DONE
python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' || fail "GPU not visible"

if [ ! -f $LORA/TRAIN_DONE ]; then
  RES=""; [ -d $LORA/last_lora ] && [ -f $LORA/trainer_state.pt ] && RES="--resume"
  say "training $NAME from $BASE $RES"
  python -u scripts/train_whisper_r3.py --base-model "$BASE" --train-manifest data/r3/train_r3.jsonl \
     --val-manifest data/r3/val_final_r3.jsonl --val-eval-manifest data/r3/val_eval_r3_600.jsonl \
     --context-prompts data/r3/context_prompts.json --output-dir $LORA --epochs 2 $RES "$@" >> $L/train_$NAME.log 2>&1 \
     || fail "training (see $L/train_$NAME.log)"
fi
[ -f $LORA/TRAIN_DONE ] || fail "no TRAIN_DONE marker"
say "training done"

for beta in 1.0 0.85 0.7; do
  tag=$NAME; [ "$beta" != "1.0" ] && tag=${NAME}_soup${beta#0.}
  exp=models/exports/$tag
  if [ ! -s $exp/model.safetensors ] || [ ! -f $exp/EXPORT_DONE ]; then
    say "export $tag (beta=$beta)"
    extra=""; [ "$beta" != "1.0" ] && extra="--post-soup-beta $beta"
    CUDA_VISIBLE_DEVICES="" python scripts/train_whisper_danglish.py --export-only --base-model "$BASE" \
       --lora-dir $LORA/best_lora --export-dir $exp $extra --export-ggml --quantize q8_0,q5_0 >> $L/export_$NAME.log 2>&1 \
       || fail "export $tag (see $L/export_$NAME.log)"
    touch $exp/EXPORT_DONE
  fi
  for beams in 5 1; do
    cfg=$tag; [ $beams = 1 ] && cfg=${tag}_b1
    [ -f $D/$cfg/DONE ] && continue
    mkdir -p $D/$cfg
    say "decode $cfg"
    python scripts/ensemble_asr.py --manifest $DEV $BENCH --out-dir $D/$cfg --num-beams $beams --batch-size 16 \
       --mem-fraction 0.25 --members r3=$exp >> $D/$cfg.log 2>&1 && touch $D/$cfg/DONE || fail "decode $cfg"
  done
done
if [ ! -f $D/ours_b1/DONE ]; then      # greedy baseline of the current production lineage
  mkdir -p $D/ours_b1
  python scripts/ensemble_asr.py --manifest $DEV $BENCH --out-dir $D/ours_b1 --num-beams 1 --batch-size 16 \
     --mem-fraction 0.25 --members ours=models/exports/turbo_danglish_v2_soup85 >> $D/ours_b1.log 2>&1 && touch $D/ours_b1/DONE || fail "decode ours_b1"
fi
SYS="ours,ours_b1,$NAME,${NAME}_b1,${NAME}_soup85,${NAME}_soup85_b1,${NAME}_soup7,${NAME}_soup7_b1"
research/lbvenv/bin/python scripts/score_hyps.py \
  --ref eval_fleurs_da=data/eval/eval_fleurs_da.jsonl@da --ref eval_cv17_da=data/eval/eval_cv17_da.jsonl@da \
  --ref eval_coral_conv=data/eval/eval_coral_conv.jsonl@da --ref eval_hard_danglish=data/eval/eval_hard_danglish.jsonl@danglish \
  --ref eval_real_podcast_danglish=data/eval/eval_real_podcast_danglish.jsonl@danglish \
  --ref eval_fleurs_en=data/eval/eval_fleurs_en.jsonl@en \
  --hyp-root $D --systems "$SYS" --baseline ours_b1 --out $D/scores_$NAME > $L/score_$NAME.log 2>&1 || fail "scoring"
date +%FT%T > $L/${NAME}_CHAIN_DONE
say "CHAIN DONE"
