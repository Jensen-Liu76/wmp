#!/usr/bin/env bash
# Sweep 5: confirm the athena autonomous-loop winners on the full 300 val scenes x seeds 0/2/3.
# temp 0.5 (policy sampling noise x0.5) and temp 0.5 + agg max, on top of c32 tau0.5 timeout64 (1.567).
# Compare: python3 scripts_wmp/compare.py results/sweep4:candidates32_execute1_generate16_tau0.5_timeout64 results/sweep5
set -o pipefail
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64"
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --gpus 1,2,3 --workers 18 --out-dir results/sweep5 \
  --configs \
    "{$B,\"temp\":0.5}" \
    "{$B,\"temp\":0.5,\"agg\":\"max\"}" \
  2>&1 | tee results/sweep5.log
echo EVAL_EXIT=$? >> results/sweep5.log
