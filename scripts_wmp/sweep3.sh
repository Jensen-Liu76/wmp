#!/usr/bin/env bash
# Sweep 3: structural planner changes on top of the best tuned config (c32, tau 0.5).
# Screen on 100 val scenes x seeds 0/2/3; compare against the same pairs of sweep2 c32 tau0.5:
#   python3 scripts_wmp/compare.py results/sweep2:candidates32_execute1_generate16_tau0.5 results/sweep3
set -o pipefail
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5"
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 100 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --gpus 4,5,6,7 --workers 20 --out-dir results/sweep3 \
  --configs \
    "{$B,\"lookahead\":1,\"agg\":\"last\"}" \
    "{$B,\"lookahead\":2,\"agg\":\"last\"}" \
    "{$B,\"lookahead\":2,\"agg\":\"mean\"}" \
    "{$B,\"timeout\":64}" \
    "{$B,\"timeout\":96}" \
  2>&1 | tee results/sweep3.log
echo EVAL_EXIT=$? >> results/sweep3.log
