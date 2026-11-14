#!/bin/bash
cd ~/bonsai-eval
( modal run --detach guide.py --mode steps --system bin --vals 8 --seeds 0,1 --tagbase stepsbin > logs_stepsbin.gen 2>&1 && modal run score.py --tag stepsbin_8_r512 > logs_stepsbin_8_r512.score 2>&1 ) &
( modal run --detach gen.py --system ref --quant hqq3g64 --tag ref_hqq3g64_r512 > logs_ref_hqq3g64_r512.gen 2>&1 && modal run score.py --tag ref_hqq3g64_r512 > logs_ref_hqq3g64_r512.score 2>&1 ) &
( modal run --detach gen.py --system bin --dtype fp16 --tag bin_fp16_r512 > logs_bin_fp16_r512.gen 2>&1 && modal run score.py --tag bin_fp16_r512 > logs_bin_fp16_r512.score 2>&1 ) &
( modal run --detach gen.py --system ref --dtype fp16 --tag ref_fp16_r512 > logs_ref_fp16_r512.gen 2>&1 && modal run score.py --tag ref_fp16_r512 > logs_ref_fp16_r512.score 2>&1 ) &
( modal run dpg_score.py --tag smoke_dpg > dpg_smoke3.log 2>&1 ) &
wait; echo DAY2DONE
