#!/usr/bin/env bash
# Re-run two sweep-1 episodes where tau 1.0 fails but tau 0.4 stacks, with videos.
# Top half of each video = current camera views, bottom half = active subgoal frame.
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
run() {  # $1 scene seed, $2 sample seed
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --start-seed $1 --scenes 1 --videos 1 --target-count 4 --horizon 1795 --sample-seeds $2 \
  --gpus 0 --workers 2 --out-dir /tmp/liu76_videos \
  --configs \
    "{\"candidates\":16,\"generate\":16,\"execute\":1,\"tau\":0.4}" \
    "{\"candidates\":16,\"generate\":16,\"execute\":1,\"tau\":1.0}"
}
run 100684 2 && run 100060 0
echo EVAL_EXIT=$?
