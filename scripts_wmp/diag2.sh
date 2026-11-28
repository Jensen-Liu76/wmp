#!/usr/bin/env bash
# Grasp diagnostic 2: same as diag1 (best config, 100 val scenes, sample 0) plus commanded
# finger/wrist targets; then the scripted controller on the same scenes. GPU 2 only.
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
PYTHONPATH=. python scripts_wmp/diag_grasp.py \
  --config "{\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64}" \
  --scenes 100 --sample-seed 0 --gpus 2 --workers 8 --out results/diag2 2>&1 | tee results/diag2.log
PYTHONPATH=. python scripts_wmp/diag_scripted.py --scenes 100 --gpus 2 --workers 8 --out results/diag2_scripted 2>&1 | tee results/diag2_scripted.log
