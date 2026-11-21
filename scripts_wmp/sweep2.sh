#!/usr/bin/env bash
# Sweep 2: candidates=32 x tau 0.3/0.4/0.5, full 300 val scenes x seeds 0/2/3.
# Compare against results/baseline (c16, tau 0.25; mean 1.364) with scripts_wmp/compare.py.
set -o pipefail
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --gpus 4,5,6,7 --workers 20 --out-dir results/sweep2 \
  --configs \
    '{"candidates":32,"generate":16,"execute":1,"tau":0.4}' \
    '{"candidates":32,"generate":16,"execute":1,"tau":0.3}' \
    '{"candidates":32,"generate":16,"execute":1,"tau":0.5}' \
  2>&1 | tee results/sweep2.log
echo EVAL_EXIT=$? >> results/sweep2.log
