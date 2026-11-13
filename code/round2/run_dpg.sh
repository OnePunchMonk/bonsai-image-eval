#!/bin/bash
cd ~/bonsai-eval
while IFS='|' read -r tag args; do
  ( modal run --detach gen.py $args --bench dpg --res 1024 --tag $tag > logs_$tag.gen 2>&1 && modal run dpg_score.py --tag $tag > logs_$tag.score 2>&1 ) &
done <<'LIST'
ref_dpg_r1024|--system ref
tern_dpg_r1024|--system tern
bin_dpg_r1024|--system bin
nf4_dpg_r1024|--system ref --quant nf4
LIST
wait; echo DPGDONE
