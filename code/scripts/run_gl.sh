#!/bin/bash
cd ~/bonsai-eval
for a in gemlite unpacked; do
 ( modal run --detach gl.py --arm $a --tag gl_${a}_r512 > logs_gl_$a.gen 2>&1 && modal run score.py --tag gl_${a}_r512 > logs_gl_$a.score 2>&1 ) &
done
wait; echo GLDONE
