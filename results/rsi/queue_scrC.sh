cd /data/sanupam/online-VLA-rl/liu76/wm/cis6280-final-project
until grep -q EVAL_EXIT results/rsi/scrA/log; do sleep 30; done
sleep 60
B="\"candidates\":32,\"generate\":16,\"execute\":1,\"tau\":0.5,\"timeout\":64"
scripts_wmp/rsi/launch.sh scrC search 18 "{$B,\"unc_w\":0.5}" "{$B,\"unc_w\":1}" "{$B,\"elite_mean\":8}" > results/rsi/queue_scrC.out 2>&1
