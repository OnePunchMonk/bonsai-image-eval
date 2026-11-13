#!/bin/bash
cd ~/bonsai-eval
for t in bin_now_r512 ag_2_r512 cfgbin_1p5_r512 cfgref_2_r512; do modal run score.py --tag $t > logs_$t.score 2>&1 & done
modal run div.py --tags cfgbin_1p5_r512,cfgbin_2_r512,cfgbin_3_r512,cfgref_2_r512,bin_now_r512,ref_now_r512 > div3.log 2>&1 &
wait; echo SCORE4DONE
