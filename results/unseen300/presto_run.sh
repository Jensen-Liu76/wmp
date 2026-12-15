#!/bin/bash
# Unseen-scene check, sample seeds 2 3 (seed 0 ran on athena): scenes start seed 103241 (never used in development).
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
export MUJOCO_GL=egl
FINAL={\"candidates\":32,\"generate\":16,\"execute\":1,\"graphs\":true,\"tau\":0.5,\"timeout\":64,\"temp\":0.5,\"agg\":\"max\"}
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal --goals dataset/goals/scripted-unseen300-every80/goals.npz --start-seed 103241 --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 2 3 --gpus 1,2,3,6 --workers 24 --out-dir results/unseen300 --configs "{}" "$FINAL"
echo "EXIT=$?"
echo ALL_DONE
