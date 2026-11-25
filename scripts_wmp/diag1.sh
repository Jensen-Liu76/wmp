#!/usr/bin/env bash
# Grasp diagnostic: best config (c32 tau0.5 timeout64), 100 val scenes, sample seed 0, GPU 0.
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
PYTHONPATH=. python scripts_wmp/diag_grasp.py \
  --config "{\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64}" \
  --scenes 100 --sample-seed 0 --gpus 0 --workers 8 --out results/diag1 2>&1 | tee results/diag1.log
