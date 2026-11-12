#!/bin/bash
cd ~/bonsai-eval
while IFS='|' read -r tag args; do
  ( modal run --detach gen.py $args --tag $tag > logs_$tag.gen 2>&1 && modal run score.py --tag $tag > logs_$tag.score 2>&1 ) &
done <<'LIST'
ref_prism_r512|--system ref --te prism_hqq
bin_prism_r512|--system bin --te prism_hqq
ref_s4567_fp_r512|--system ref --seeds 4,5,6,7
bin_s4567_fp_r512|--system bin --seeds 4,5,6,7
ref_s4567_prism_r512|--system ref --te prism_hqq --seeds 4,5,6,7
bin_s4567_prism_r512|--system bin --te prism_hqq --seeds 4,5,6,7
LIST
wait; echo REPLDONE
