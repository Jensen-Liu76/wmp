#!/bin/bash
# Unseen-scene check: the 300 validation scenes after the development set (start seed 103241),
# never used for planner selection. Final config vs default planner, sample seeds 0 2 3 (seed 0 first).
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
R=/data/sanupam/online-VLA-rl/liu76/wm/cis6280-final-project
G=$R/dataset/goals/scripted-unseen300-every80
if [ ! -f $G/goals.npz ]; then
  # goals.py sets MUJOCO_EGL_DEVICE_ID directly; EGL device 0 = physical GPU 1.
  python -m assignment.training.planning.goals --out $G --split val --start-seed 103241 --scenes 300 --every 80 --gpus 0 --workers 24 || exit 1
fi
cd $R/results/rsi/official_batch/src
FINAL={\"candidates\":32,\"generate\":16,\"execute\":1,\"graphs\":true,\"tau\":0.5,\"timeout\":64,\"temp\":0.5,\"agg\":\"max\"}
for SS in "0" "2 3"; do
  python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal --goals $G/goals.npz --start-seed 103241 --scenes 300 --target-count 4 --horizon 1795 --sample-seeds $SS --gpus 1 --workers 20 --out-dir $R/results/unseen300 --configs "{}" "$FINAL"
  echo "SEEDS $SS EXIT=$?"
done
echo ALL_DONE
