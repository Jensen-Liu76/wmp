source /data/sanupam/online-VLA-rl/liu76/wm/env.sh; cd /data/sanupam/online-VLA-rl/liu76/wm/cis6280-final-project/results/rsi/hold_c32_notemp/src
python -c 'import assignment.training.planning.agent as a; print("code:", a.__file__)'
python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz --start-seed 101086 --scenes 200 --target-count 4 --horizon 1795 --sample-seeds 0 --gpus 1 --workers 16 --out-dir /data/sanupam/online-VLA-rl/liu76/wm/cis6280-final-project/results/rsi/hold_c32_notemp --configs \{\"candidates\":32\,\"generate\":16\,\"execute\":1\,\"timeout\":64\,\"agg\":\"max\"\,\"tau\":0.25\}
echo EVAL_EXIT=$?
