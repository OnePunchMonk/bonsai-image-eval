#!/bin/bash
cd ~/bonsai-eval
while IFS='|' read -r tag args; do
  ( modal run --detach gen.py $args --tag $tag > logs_$tag.gen 2>&1 && modal run score.py --tag $tag > logs_$tag.score 2>&1 ) &
done <<'LIST'
ref_now_r512|--system ref
bin_now_r512|--system bin
hyb_dbl_img_attn_r512|--system bin --seeds 0 --hybrid dbl_img_attn
hyb_dbl_txt_attn_r512|--system bin --seeds 0 --hybrid dbl_txt_attn
hyb_dbl_img_mlp_r512|--system bin --seeds 0 --hybrid dbl_img_mlp
hyb_dbl_txt_mlp_r512|--system bin --seeds 0 --hybrid dbl_txt_mlp
hyb_sgl_in_r512|--system bin --seeds 0 --hybrid sgl_in
hyb_sgl_out_r512|--system bin --seeds 0 --hybrid sgl_out
hyb_other_r512|--system bin --seeds 0 --hybrid other
hyb_sgl_early_r512|--system bin --seeds 0 --hybrid sgl_early
hyb_sgl_late_r512|--system bin --seeds 0 --hybrid sgl_late
hyb_all_dbl_r512|--system bin --seeds 0 --hybrid all_dbl
hyb_all_sgl_r512|--system bin --seeds 0 --hybrid all_sgl
LIST
wait; echo LESIONDONE
