#!/bin/bash
# Pixel-perturbation sensitivity test, run after the official batch. Runs inside tmux rsi-perturb-wait,
# so the training chain (which waits for no rsi-* session) keeps yielding GPU 1 to it.
# 1) smoke (2 scenes) of the final config with pix_noise 4; 2) SEARCH split (val scenes 1-100, sample seed 0):
#    BEST0 (+graphs) and the final config, each with two different pixel-noise streams (pix_seed 1, 2).
set -u
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
cd "$WM/cis6280-final-project"
log() { echo "[$(date '+%F %T')] $*"; }
log "waiting for rsi-official_batch"
while tmux has-session -t rsi-official_batch 2>/dev/null; do sleep 120; done
log "batch done: $(ls results/rsi/official_batch/*.json | wc -l) JSONs"
FIN='"candidates":32,"generate":16,"execute":1,"graphs":true,"tau":0.5,"timeout":64,"temp":0.5,"agg":"max"'
B0='"candidates":32,"generate":16,"execute":1,"graphs":true,"tau":0.5,"timeout":64'
bash scripts_wmp/rsi/launch.sh perturb_smoke smoke 2 "{$FIN,\"pix_noise\":4,\"pix_seed\":1}" || { log "smoke launch failed"; exit 1; }
while tmux has-session -t rsi-perturb_smoke 2>/dev/null; do sleep 30; done
grep -q "EVAL_EXIT=0" results/rsi/perturb_smoke/log || { log "smoke failed"; tail -20 results/rsi/perturb_smoke/log; exit 1; }
log "smoke ok: $(python -c "import json,glob; d=json.load(open(glob.glob('results/rsi/perturb_smoke/*.json')[0])); print([e['max_placed'] for e in d['episodes']], [e['agent_s'] for e in d['episodes']])")"
bash scripts_wmp/rsi/launch.sh perturb search 20 \
  "{$FIN,\"pix_noise\":4,\"pix_seed\":1}" "{$FIN,\"pix_noise\":4,\"pix_seed\":2}" \
  "{$B0,\"pix_noise\":4,\"pix_seed\":1}" "{$B0,\"pix_noise\":4,\"pix_seed\":2}" || { log "perturb launch failed"; exit 1; }
log "perturb launched"
while tmux has-session -t rsi-perturb 2>/dev/null; do sleep 120; done
log "PERTURB DONE: $(tail -1 results/rsi/perturb/log)"
