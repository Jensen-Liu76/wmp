"""Compare planner configs against baseline on identical (scene, sample_seed) pairs.
usage: compare.py BASELINE_DIR[:TAG] SWEEP_DIR
(TAG picks one config from a multi-config baseline dir, e.g. results/sweep2:candidates32_execute1_generate16_tau0.5)"""
import json, glob, sys, re, random, statistics as st
from collections import defaultdict

def load(d):
    runs = defaultdict(dict)  # tag -> {(scene, sample): episode}
    for f in glob.glob(d + "/*.json"):
        r = json.load(open(f))
        tag = re.search(r"\.goal\.([^.]+(?:\.[0-9]+)?[^.]*)\.val", f).group(1)
        for e in r["episodes"]:
            runs[tag][(e["scene_seed"], r["sample_seed"])] = e
    return runs

bdir, _, btag = sys.argv[1].partition(":")
base = load(bdir); btag = btag or next(iter(base)); base = base[btag]
bname = "base " + btag.replace("_execute1_generate16", "")
sweep = load(sys.argv[2])
keys = sorted(set.intersection(*[set(v) for v in sweep.values()]) & set(base))
print(f"paired episodes: {len(keys)} ({len({k[0] for k in keys})} scenes x {len({k[1] for k in keys})} seeds)\n")
rng = random.Random(0)
def row(name, eps, ref=None):
    mb = st.mean(e["max_placed"] for e in eps)
    ge = [sum(e["max_placed"] >= k for e in eps) / len(eps) * 100 for k in (1, 2, 3, 4)]
    prog = st.mean(e["goal_index"] for e in eps)
    agent = st.mean(e["agent_s"] for e in eps)
    seeds = sorted({k[1] for k in keys})
    per = [st.mean(e["max_placed"] for k, e in zip(keys, eps) if k[1] == s) for s in seeds]
    diff = ""
    if ref is not None:
        d = [a["max_placed"] - b["max_placed"] for a, b in zip(eps, ref)]
        boots = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(2000))
        diff = f"{st.mean(d):+.3f} [{boots[50]:+.3f},{boots[1949]:+.3f}]"
    print(f"{name:52s} {mb:5.3f}  " + " ".join(f"{p:5.3f}" for p in per) +
          "  " + " ".join(f"{g:5.1f}" for g in ge) + f"  {prog:5.1f}  {agent:6.1f}  {diff}")
print(f"{'config':52s} {'mean':>5s}  {'s0':>5s} {'s2':>5s} {'s3':>5s}  {'>=1':>5s} {'>=2':>5s} {'>=3':>5s} {'4':>5s}  {'goal#':>5s}  {'agent_s':>6s}  diff vs base [95% CI]")
ref = [base[k] for k in keys]
row(bname, ref)
for tag in sorted(sweep):
    row(tag.replace("_execute1_generate16", ""), [sweep[tag][k] for k in keys], ref)
