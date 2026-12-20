#!/usr/bin/env bash
# Round-3 teacher selection and benchmark decoding.
# Every configuration decodes the dev sets and the Benchmark-v2 clips in one model load:
#   research/dev_r3/<config>/<manifest stem>.jsonl  (+ DONE marker, <config>.log)
# usage: r3_dev_compare.sh smoke | run <config>... | args <config> | singles | teachers | diag | prompt | score [args]
set -u
cd ~/danglish-asr
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OURS=models/exports/turbo_danglish_v2_soup85
OURS_W=models/exports/turbo_danglish_v2_whisper
OURS_L=models/exports/lv3_danglish_v1_soup85
OURS_LW=models/exports/lv3_danglish_v1_whisper
EDDA=danish-foundation-models/edda-v0.2
EDDA_L=danish-foundation-models/edda-v0.2-large
STOCK_T=openai/whisper-large-v3-turbo
STOCK_L=openai/whisper-large-v3
D=research/dev_r3
DEV="data/eval/eval_fleurs_da.jsonl data/eval/eval_cv17_da.jsonl data/eval/eval_coral_conv.jsonl data/eval/eval_hard_danglish.jsonl data/eval/eval_real_podcast_danglish.jsonl data/eval/eval_fleurs_en.jsonl"
BENCH=${BENCH:-data/r3/bench_v2_clips.jsonl}   # data/r3/dev_only/bench_v2_clips.jsonl: dev half only (same output files)
mkdir -p $D

cfg() {
  case "$1" in
    # single systems
    ours)          echo "--members ours=$OURS" ;;
    ours_w)        echo "--members ours=$OURS_W" ;;
    ours_l)        echo "--members oursl=$OURS_L" ;;
    ours_lw)       echo "--members oursl=$OURS_LW" ;;
    stock_turbo)   echo "--members stock=$STOCK_T" ;;
    stock_lv3)     echo "--members stock=$STOCK_L" ;;
    edda)          echo "--members edda=$EDDA" ;;
    edda_l)        echo "--members eddal=$EDDA_L" ;;
    edda_duo)      echo "--members eddal=$EDDA_L edda=$EDDA" ;;
    # teacher candidates (first member runs the beam and sets the writing style)
    t_duo_st)      echo "--members ours=$OURS:0.6 stock=$STOCK_T:0.4" ;;
    t_trio_st_e)   echo "--members ours=$OURS:0.5 stock=$STOCK_T:0.35 edda=$EDDA:0.15 --plain-members edda" ;;
    t_duo_sl)      echo "--members ours=$OURS:0.6 stock=$STOCK_L:0.4" ;;
    t_duo_ol)      echo "--members ours=$OURS:0.5 oursl=$OURS_L:0.5" ;;
    t_duo_ol_ctx)  echo "--members ours=$OURS:0.5 oursl=$OURS_L:0.5 --prompt-field ctx_prompt" ;;   # podcast sets only (MANIFESTS)
    t_trio_l)      echo "--members ours=$OURS:0.4 oursl=$OURS_L:0.3 stock=$STOCK_L:0.3" ;;
    t_quad_l_e)    echo "--members ours=$OURS:0.35 oursl=$OURS_L:0.25 stock=$STOCK_L:0.25 eddal=$EDDA_L:0.15 --plain-members eddal" ;;
    # diagnostics
    d_duo_st_eq)   echo "--members ours=$OURS stock=$STOCK_T" ;;
    d_trio_naive)  echo "--members ours=$OURS stock=$STOCK_T edda=$EDDA" ;;
    d_trio_style)  echo "--members ours=$OURS stock=$STOCK_T edda=$EDDA --plain-members edda" ;;
    d_duo_style)   echo "--members ours=$OURS edda=$EDDA --plain-members edda" ;;
    d_trio_e30)    echo "--members ours=$OURS:0.4 stock=$STOCK_T:0.3 edda=$EDDA:0.3 --plain-members edda" ;;
    *) return 1 ;;
  esac
}

run() {   # run <name> [extra ensemble_asr args]; MANIFESTS / BEAMS / BS / MEMF override defaults
  local name=$1; shift
  local out=$D/$name args
  args=$(cfg "$name") || { echo "[unknown config] $name"; return 2; }
  if [ -f "$out/DONE" ]; then echo "[skip] $name"; return 0; fi
  mkdir -p "$out"
  local t0=$(date +%s)
  if .venv/bin/python scripts/ensemble_asr.py --manifest ${MANIFESTS:-$DEV $BENCH} --out-dir "$out" \
        --num-beams ${BEAMS:-5} --batch-size ${BS:-16} --mem-fraction ${MEMF:-0.25} $args "$@" >> "$D/$name.log" 2>&1; then
    touch "$out/DONE"
    echo "[done] $name in $(( $(date +%s) - t0 ))s  rtfx: $(grep -h -o '"rtfx": [0-9.]*' $out/*.summary.json | cut -d' ' -f2 | tr '\n' ' ')"
  else
    echo "[FAIL] $name"; tail -n 12 "$D/$name.log"
    return 1
  fi
}

stage=${1:-}; shift || true
case "$stage" in
  smoke)
    M=research/dev_r3_misc; rm -rf $M/_smoke $M/_smoke.log; mkdir -p $M/_smoke
    for bs in 16 32; do
      .venv/bin/python scripts/ensemble_asr.py --manifest data/eval/eval_real_podcast_danglish.jsonl --out-dir $M/_smoke/bs$bs --limit 96 \
         --num-beams 5 --batch-size $bs --mem-fraction 0.25 $(cfg t_trio_st_e) >> $M/_smoke.log 2>&1 || { echo "[FAIL] smoke"; tail -n 25 $M/_smoke.log; exit 1; }
    done
    head -n 5 $M/_smoke/bs16/eval_real_podcast_danglish.jsonl | cut -c1-400
    grep -E "style tables|loaded|DONE|unavailable" $M/_smoke.log | cut -c1-420
    ;;
  run)      for c in "$@"; do run "$c" || exit 1; done ;;
  args)     cfg "${1:-}" || { echo "[unknown config] ${1:-}" >&2; exit 2; } ;;
  singles)  for c in ours stock_turbo edda ours_w stock_lv3 ours_l edda_l edda_duo; do run "$c"; done ;;   # Turbo-size first
  teachers) for c in t_duo_st t_trio_st_e t_duo_ol t_duo_sl t_trio_l t_quad_l_e; do run "$c"; done ;;   # cheap first
  diag)     for c in d_duo_st_eq d_trio_naive d_trio_style d_duo_style d_trio_e30; do MANIFESTS="$DEV" run "$c"; done ;;
  prompt)   # prompt <config>: the same teacher with and without the per-episode context prompt
    c=${1:-t_duo_st}; M=research/dev_r3_misc/prompt
    for v in noprompt ctx; do
      [ -f $M/${c}_$v/DONE ] && continue
      mkdir -p $M/${c}_$v
      extra=""; [ $v = ctx ] && extra="--prompt-field ctx_prompt"
      .venv/bin/python scripts/ensemble_asr.py --manifest data/r3/dev_podcast_ctx.jsonl --out-dir $M/${c}_$v --num-beams 5 \
         --batch-size 16 --mem-fraction 0.25 $(cfg $c) $extra > $M/${c}_$v.log 2>&1 && touch $M/${c}_$v/DONE || { echo "[FAIL] prompt $v"; tail -n 12 $M/${c}_$v.log; }
    done
    research/lbvenv/bin/python scripts/score_hyps.py --ref dev_podcast_ctx=data/r3/dev_podcast_ctx.jsonl@danglish --hyp-root $M --out $M/scores
    ;;
  score)
    research/lbvenv/bin/python scripts/score_hyps.py \
      --ref eval_fleurs_da=data/eval/eval_fleurs_da.jsonl@da --ref eval_cv17_da=data/eval/eval_cv17_da.jsonl@da \
      --ref eval_coral_conv=data/eval/eval_coral_conv.jsonl@da --ref eval_hard_danglish=data/eval/eval_hard_danglish.jsonl@danglish \
      --ref eval_real_podcast_danglish=data/eval/eval_real_podcast_danglish.jsonl@danglish \
      --ref eval_fleurs_en=data/eval/eval_fleurs_en.jsonl@en \
      --hyp-root $D --baseline ours --out $D/scores "$@"
    ;;
  *) echo "usage: $0 smoke | run <config>... | singles | teachers | diag | prompt [config] | score"; exit 2 ;;
esac
