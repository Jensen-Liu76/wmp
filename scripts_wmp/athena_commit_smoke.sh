#!/usr/bin/env bash
# commit rule smoke test: 1 scene, commit=0.1, athena GPU 1.
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64"
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 1 --target-count 4 --horizon 1795 --sample-seeds 0 --gpus 1 --workers 1 --out-dir results/commit_smoke \
  --configs "{$B,\"commit\":0.1}" > results/commit_smoke.log 2>&1
echo SMOKE_EXIT=$? >> results/commit_smoke.log
