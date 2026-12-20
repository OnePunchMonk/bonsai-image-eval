#!/bin/bash
# one line per run: tag|gen args
cd ~/bonsai-eval
while IFS='|' read -r tag args; do
  case "$tag" in ''|'#'*) continue;; esac
  ( modal run --detach gen.py $args --tag $tag > logs_$tag.gen 2>&1 && modal run score.py --tag $tag > logs_$tag.score 2>&1 ) &
done <<'LIST'
tern_r512|--system tern
ref_nf4_r512|--system ref --quant nf4
# ref_int8_r512 (--quant int8 = bitsandbytes LLM.int8) was a NO-OP/invalid run, see flagged/; the valid INT8 row is --quant int8rtn:
ref_int8rtn_r512|--system ref --quant int8rtn
# ref_teBin / bin_teRef / tern_teRef (--te bin|ref) were no-ops (the repos ship the same FP encoder); gen.py now rejects those flags.
ref_r1024|--system ref --res 1024 --seeds 0,1
bin_r1024|--system bin --res 1024 --seeds 0,1
LIST
wait
echo ALLDONE
