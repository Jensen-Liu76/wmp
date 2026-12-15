#!/usr/bin/env bash
# Rerun wrist_w 0.1 (its pool died when 4x8 workers ran at once) after the other three finish.
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
until grep -q SCREEN_DONE results/athena_screen/done.log 2>/dev/null; do sleep 60; done
rm -rf results/athena_screen/w0.1
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64"
D="\"wrist_decoder\":\"results/decoders/wrist_diag2.npz\""
PYTHONPATH=. python scripts_wmp/diag_grasp.py --config "{$B,$D,\"wrist_w\":0.1}" --scenes 100 --sample-seed 0 \
  --gpus 1 --workers 12 --out results/athena_screen/w0.1 > results/athena_screen/w0.1.log 2>&1
echo W01_DONE >> results/athena_screen/done.log
