#!/bin/bash
cd ~/bonsai-eval
for c in dbl_img_attn dbl_txt_attn dbl_img_mlp dbl_txt_mlp sgl_in sgl_out other sgl_early sgl_late all_dbl all_sgl; do
  t=rev_${c}_r512
  ( modal run --detach gen.py --system ref --seeds 0 --hybrid $c --hybrid-from bin --tag $t > logs_$t.gen 2>&1 && modal run score.py --tag $t > logs_$t.score 2>&1 ) &
done
wait; echo REVDONE
