#!/usr/bin/env bash
# Sweep 1: tau (candidates=16) and candidates (tau=0.25), 100 val scenes x seeds 0/2/3.
# Baseline (c16, tau 0.25) = first 100 scenes of results/baseline.
set -o pipefail
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 100 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --gpus 0,1,2,3,5,7 --workers 24 --out-dir results/sweep1 \
  --configs \
    '{"candidates":16,"generate":16,"execute":1,"tau":0.4}' \
    '{"candidates":16,"generate":16,"execute":1,"tau":0.6}' \
    '{"candidates":16,"generate":16,"execute":1,"tau":0.8}' \
    '{"candidates":16,"generate":16,"execute":1,"tau":1.0}' \
    '{"candidates":32,"generate":16,"execute":1,"tau":0.25}' \
    '{"candidates":64,"generate":16,"execute":1,"tau":0.25}' \
  2>&1 | tee results/sweep1.log
echo EVAL_EXIT=$? >> results/sweep1.log
