#!/usr/bin/env bash
# Smoke test on athena: best config, 1 val scene, sample seed 0, GPU 1.
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 1 --target-count 4 --horizon 1795 --sample-seeds 0 \
  --gpus 1 --workers 1 --out-dir results/athena_smoke \
  --configs "{\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64}" 2>&1 | tee results/athena_smoke.log
echo SMOKE_EXIT=${PIPESTATUS[0]} >> results/athena_smoke.log
