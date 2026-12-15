#!/usr/bin/env bash
# wrist_w screen on athena GPU 1: baseline (best config) + wrist_w 0.03/0.1/0.3,
# 100 val scenes, sample 0, all four in parallel on the same GPU (paired comparison).
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64"
D="\"wrist_decoder\":\"results/decoders/wrist_diag2.npz\""
mkdir -p results/athena_screen
run() { PYTHONPATH=. python scripts_wmp/diag_grasp.py --config "$2" --scenes 100 --sample-seed 0 \
          --gpus 1 --workers 8 --out results/athena_screen/$1 > results/athena_screen/$1.log 2>&1; }
run base "{$B}" &
for w in 0.03 0.1 0.3; do run w$w "{$B,$D,\"wrist_w\":$w}" & done
wait
echo SCREEN_DONE >> results/athena_screen/done.log
