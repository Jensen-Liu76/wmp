#!/usr/bin/env bash
# Wait until some GPU is idle (util < 5% and < 1 GB used on 3 checks 2 min apart), then screen
# wrist_w 0.03 / 0.1 / 0.3 on top of the best config: 100 val scenes, sample 0 (paired with diag2).
cd ~/wmp/cis6280-final-project
source ~/wmp/.venv/bin/activate
LOG=results/screen_wrist.log
echo "waiting for an idle GPU since $(date)" > $LOG
declare -A streak
while true; do
  while IFS=', ' read -r idx util mem; do
    if [ "$util" -lt 5 ] && [ "$mem" -lt 1000 ]; then streak[$idx]=$(( ${streak[$idx]:-0}+1 )); else streak[$idx]=0; fi
  done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits)
  G=""
  for idx in "${!streak[@]}"; do [ "${streak[$idx]}" -ge 3 ] && G=$idx && break; done
  [ -n "$G" ] && break
  sleep 120
done
echo "GPU $G idle at $(date); launching" >> $LOG
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64,\"wrist_decoder\":\"results/decoders/wrist_diag2.npz\""
for W in 0.03 0.1 0.3; do
  PYTHONPATH=. python scripts_wmp/diag_grasp.py --config "{$B,\"wrist_w\":$W}" \
    --scenes 100 --sample-seed 0 --gpus $G --workers 8 --out results/screen_wrist/w$W > results/screen_wrist_w$W.log 2>&1 &
done
wait
echo "SCREEN_DONE $(date)" >> $LOG
