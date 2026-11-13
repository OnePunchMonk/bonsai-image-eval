#!/bin/bash
cd ~/bonsai-eval
score() { for t in "$@"; do modal run score.py --tag $t > logs_$t.score 2>&1 & done; wait; }
( modal run --detach guide.py --mode ag --system ref --vals 0.5,1,2 --seeds 0 --tagbase ag > logs_ag.gen 2>&1 && score ag_0p5_r512 ag_1_r512 ag_2_r512 ) &
( modal run --detach guide.py --mode steps --system ref --vals 8 --seeds 0 --tagbase steps > logs_steps.gen 2>&1 && score steps_8_r512 ) &
( modal run --detach guide.py --mode cfg --system bin --vals 1.5 --seeds 0,1 --tagbase cfgbin > logs_cfgbin15.gen 2>&1 && score cfgbin_1p5_r512 ) &
( modal run --detach guide.py --mode cfg --system bin --vals 2 --seeds 0,1 --tagbase cfgbin > logs_cfgbin2.gen 2>&1 && score cfgbin_2_r512 ) &
( modal run --detach guide.py --mode cfg --system bin --vals 3 --seeds 0,1 --tagbase cfgbin > logs_cfgbin3.gen 2>&1 && score cfgbin_3_r512 ) &
( modal run --detach guide.py --mode cfg --system ref --vals 2 --seeds 0,1 --tagbase cfgref > logs_cfgref2.gen 2>&1 && score cfgref_2_r512 ) &
wait; echo GUIDEDONE
