#!/bin/bash
cd ~/bonsai-eval
for sys in ref bin tern; do
  tag=${sys}_hqq4_r512
  ( modal run --detach gen.py --system $sys --te hqq4 --tag $tag > logs_$tag.gen 2>&1 && modal run score.py --tag $tag > logs_$tag.score 2>&1 ) &
done
wait; echo Q5DONE
