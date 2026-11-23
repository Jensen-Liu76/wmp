#!/usr/bin/env bash
# Sweep 4: subgoal timeout 48/64 on top of c32 tau0.5, full 300 val scenes x seeds 0/2/3.
# Compare against sweep2 c32 tau0.5 (1.500):
#   python3 scripts_wmp/compare.py results/sweep2:candidates32_execute1_generate16_tau0.5 results/sweep4
set -o pipefail
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5"
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --gpus 2,3 --workers 12 --out-dir results/sweep4 \
  --configs \
    "{$B,\"timeout\":64}" \
    "{$B,\"timeout\":48}" \
  2>&1 | tee results/sweep4.log
echo EVAL_EXIT=$? >> results/sweep4.log
