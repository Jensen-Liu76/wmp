#!/usr/bin/env bash
# Smoke test for trajectory scoring / timeout: 2 scenes x seed 0.
# Config 1 must reproduce sweep2 c32 tau0.5 exactly (regression check).
set -o pipefail
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 2 --target-count 4 --horizon 1795 --sample-seeds 0 \
  --gpus 7 --workers 4 --out-dir /tmp/liu76_smoke3 \
  --configs \
    "{\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5}" \
    "{\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"lookahead\":2,\"agg\":\"mean\",\"timeout\":48}" \
  2>&1 | tee /tmp/liu76_smoke3.log
echo EVAL_EXIT=$? >> /tmp/liu76_smoke3.log
