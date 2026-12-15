cd /data/sanupam/online-VLA-rl/liu76/wm/cis6280-final-project
until grep -q EVAL_EXIT results/rsi/hold_aggmax/log; do sleep 30; done
sleep 60
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64"
scripts_wmp/rsi/launch.sh scrD search 16 "{$B,\"temp\":0.5,\"agg\":\"max\"}" "{$B,\"temp\":0.3}" "{$B,\"temp\":0.4}" > results/rsi/queue_scrD.out 2>&1
