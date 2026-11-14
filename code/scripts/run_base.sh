#!/bin/bash
cd ~/bonsai-eval
while IFS='|' read -r tag args; do
  ( modal run --detach gen.py $args --tag $tag > logs_$tag.gen 2>&1 && modal run score.py --tag $tag > logs_$tag.score 2>&1 ) &
done <<'LIST'
ref_hqq3g64_r512|--system ref --quant hqq3g64
ref_hqq2g64_r512|--system ref --quant hqq2g64 --seeds 0
ref_hqq2g128_r512|--system ref --quant hqq2g128 --seeds 0
bin_fp16_r512|--system bin --dtype fp16
ref_fp16_r512|--system ref --dtype fp16
LIST
wait; echo BASEDONE
