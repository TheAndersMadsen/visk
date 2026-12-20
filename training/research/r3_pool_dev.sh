#!/usr/bin/env bash
# Build the dev half of Benchmark v2 from the first-wave decodes (term spots only) and score
# the old dev sets. Voters: two systems from each family; everything else adds readings only.
set -euo pipefail
cd ~/danglish-asr
VOTERS=ours,ours_l,stock_turbo,stock_lv3,edda,edda_l,hviske_v6,hviske_v5_3
EXTRAS=t_duo_st,t_trio_st_e,t_duo_sl,t_trio_l,t_quad_l_e,t_duo_ol,t_duo_ol_ctx,edda_duo,ours_w,hviske_v6_ft
OUT=research/bench_v2/pool_dev
avail=""
for s in ${EXTRAS//,/ }; do [ -f research/dev_r3/$s/DONE ] && avail="$avail,$s"; done
for s in ${VOTERS//,/ }; do [ -f research/dev_r3/$s/DONE ] || { echo "voter $s has no decodes yet"; exit 1; }; done
echo "extras available: ${avail#,}"
if ls $OUT/decisions* >/dev/null 2>&1; then echo "refusing: $OUT already has decisions"; exit 1; fi
rm -rf $OUT
research/lbvenv/bin/python scripts/r3_bench_pool.py build --clips data/r3/bench_v2_clips.jsonl --subset dev \
  --hyp-root research/dev_r3 --hyp-stem bench_v2_clips --systems $VOTERS --extra-systems "${avail#,}" \
  --out $OUT --batch ${BATCH:-60}
ls -la $OUT
