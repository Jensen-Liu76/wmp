cd /data/sanupam/online-VLA-rl/liu76/wm/cis6280-final-project
until grep -q EVAL_EXIT results/rsi/commit_hi/log; do sleep 30; done
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64"
scripts_wmp/rsi/launch.sh scrB search 16 "{$B,\"temp\":0.5}" "{$B,\"temp\":0.7}" "{$B,\"skip_ahead\":1}" "{$B,\"metric\":\"std\"}" "{$B,\"agg\":\"mean\"}" > results/rsi/queue_scrB.out 2>&1
