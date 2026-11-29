#!/usr/bin/env bash
# Launch one evaluation job on athena GPU 1 in tmux session rsi-NAME, on a frozen copy of the code.
# usage: scripts_wmp/rsi/launch.sh NAME SPLIT WORKERS CONFIG_JSON [CONFIG_JSON ...]
#   SPLIT: smoke   = val scenes 1-2 (quick crash/timing test)
#          search  = val scenes 1-100   (start seed 100000, n100)  -> screening
#          holdout = val scenes 101-300 (start seed 101086, n200)  -> confirmation only
#          official = all 300 val scenes x sample seeds 0 2 3 (course protocol, 900 episodes per config)
# Output: results/rsi/NAME/{*.json, log (ends with EVAL_EXIT=), configs.txt, code.txt, code.diff, src/}
set -e
source /data/sanupam/online-VLA-rl/liu76/wm/env.sh
NAME=$1 SPLIT=$2 W=$3; shift 3
SEEDS=0
case $SPLIT in smoke) S=100000 N=2;; search) S=100000 N=100;; holdout) S=101086 N=200;; official) S=100000 N=300 SEEDS="0 2 3";; *) echo "bad split $SPLIT"; exit 1;; esac
[ $# -ge 1 ] || { echo "need at least one config"; exit 1; }
for c in "$@"; do python -c 'import json,sys; json.loads(sys.argv[1])' "$c" || { echo "bad JSON: $c"; exit 1; }; done
# GPU etiquette: never share GPU 1 with someone else's job
others=""
for p in $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader); do
  u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' '); [ -n "$u" ] && [ "$u" != liu76 ] && others="$others $p($u)"
done
[ -z "$others" ] || { echo "GPU 1 busy:$others"; exit 2; }
avail=$(free -g | awk '/Mem/{print $7}')
[ "$avail" -ge $((3*W+10)) ] || { echo "only ${avail} GB RAM available, need $((3*W+10)) for $W workers"; exit 3; }
tmux has-session -t "rsi-$NAME" 2>/dev/null && { echo "session rsi-$NAME exists"; exit 1; }
REPO=$PWD OUT=$PWD/results/rsi/$NAME
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT/src"
cp -r assignment "$OUT/src/"; find "$OUT/src" -name __pycache__ -prune -exec rm -rf {} +
for d in checkpoints dataset cube_pick assets; do ln -s "$REPO/$d" "$OUT/src/$d"; done
printf '%s\n' "$@" > "$OUT/configs.txt"
git rev-parse HEAD > "$OUT/code.txt"; git diff HEAD -- assignment > "$OUT/code.diff"
{
  echo "source $WM/env.sh; cd $OUT/src"
  echo "python -c 'import assignment.training.planning.agent as a; print(\"code:\", a.__file__)'"
  printf 'python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz --start-seed %s --scenes %s --target-count 4 --horizon 1795 --sample-seeds %s --gpus 1 --workers %s --out-dir %s --configs' "$S" "$N" "$SEEDS" "$W" "$OUT"
  printf ' %q' "$@"; echo
  echo 'echo EVAL_EXIT=$?'
} > "$OUT/run.sh"
tmux new-session -d -s "rsi-$NAME" "bash $OUT/run.sh > $OUT/log 2>&1"
echo "launched rsi-$NAME: $SPLIT, $# config(s), $W workers -> $OUT"
