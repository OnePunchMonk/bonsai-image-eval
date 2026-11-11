#!/bin/bash
# one line per run: tag|gen args
cd ~/bonsai-eval
while IFS='|' read -r tag args; do
  ( modal run --detach gen.py $args --tag $tag > logs_$tag.gen 2>&1 && modal run score.py --tag $tag > logs_$tag.score 2>&1 ) &
done <<'LIST'
tern_r512|--system tern
ref_nf4_r512|--system ref --quant nf4
ref_int8_r512|--system ref --quant int8
ref_teBin_r512|--system ref --te bin
bin_teRef_r512|--system bin --te ref
tern_teRef_r512|--system tern --te ref
ref_r1024|--system ref --res 1024 --seeds 0,1
bin_r1024|--system bin --res 1024 --seeds 0,1
LIST
wait
echo ALLDONE
