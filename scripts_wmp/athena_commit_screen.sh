#!/usr/bin/env bash
# Commit-rule screen on athena GPU 1: baseline (best config) + commit 0.02/0.05/0.1/0.2,
# 100 val scenes, sample seed 0. GPU 1 renders non-deterministically (MSAA), so expect extra noise.
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64"
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 100 --target-count 4 --horizon 1795 --sample-seeds 0 --gpus 1 --workers 20 --out-dir results/commit_screen \
  --configs "{$B}" "{$B,\"commit\":0.02}" "{$B,\"commit\":0.05}" "{$B,\"commit\":0.1}" "{$B,\"commit\":0.2}" \
  > results/commit_screen.log 2>&1
echo EVAL_EXIT=$? >> results/commit_screen.log
