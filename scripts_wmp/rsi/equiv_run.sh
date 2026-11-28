#!/usr/bin/env bash
# Equivalence checks of the working-tree agent.py vs the frozen base_holdout copy (GPU 1).
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
export CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
B='"candidates":32,"generate":16,"execute":1,"tau":0.5,"timeout":64'
OUT=results/rsi/equiv.log; : > $OUT
python scripts_wmp/rsi/equiv_check.py results/rsi/base_holdout/src "{$B}" 100 2>&1 | grep "^config" >> $OUT
python scripts_wmp/rsi/equiv_check.py results/rsi/base_holdout/src "{$B,\"commit\":0.2}" 100 2>&1 | grep "^config" >> $OUT
echo EQUIV_DONE >> $OUT
