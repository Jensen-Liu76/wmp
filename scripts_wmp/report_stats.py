"""Statistics behind the report tables: mean boxes with 95% scene-bootstrap CIs, per-seed means, agent_s and
compute ratio vs the default planner, P(>=3), P(4), and paired differences vs the final configuration.
usage: python scripts_wmp/report_stats.py results/rsi/official_batch    (also works for results/unseen300)
Bootstrap: 10,000 resamples of scenes (seed results of a scene kept together), differences paired by scene and seed."""
import collections, glob, json, sys
import numpy as np

D = sys.argv[1].rstrip("/") + "/"
F = "aggmax_candidates32_execute1_generate16_graphsTrue_tau0.5_temp0.5_timeout64"
runs = collections.defaultdict(dict)
for f in glob.glob(D + "*.json"):
    d = json.load(open(f))
    tag = f.split("policy.goal.")[1].split(".val-t4")[0]
    runs[tag][d["sample_seed"]] = {e["scene_seed"]: e for e in d["episodes"]}


def arr(tag, key="max_placed"):
    r = runs[tag]; seeds = sorted(r); scenes = sorted(r[seeds[0]])
    return np.array([[r[s][sc][key] for s in seeds] for sc in scenes], float), seeds


n = len(next(iter(runs["default"].values())))
rng = np.random.default_rng(0); idx = rng.integers(0, n, (10000, n))


def ci(x):
    m = x.mean(1); b = m[idx].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


fm, _ = arr(F); dm, _ = arr("default"); da, _ = arr("default", "agent_s")
for tag in sorted(runs):
    x, seeds = arr(tag); a, _ = arr(tag, "agent_s"); m, lo, hi = ci(x)
    out = (f"{tag[:75]:75s} seeds{seeds} mean {m:.3f} [{lo:.3f},{hi:.3f}] per-seed {"/".join(f"{v:.3f}" for v in x.mean(0))} "
           f"agent_s {a.mean():.1f} ratio {a.mean()/da.mean():.2f} P3 {(x>=3).mean():.3f} P4 {(x>=4).mean():.3f}")
    if tag != F and x.shape == fm.shape:
        dd, l2, h2 = ci(x - fm); out += f" | vs final {dd:+.3f} [{l2:+.3f},{h2:+.3f}]"
    print(out)
dd, l, h = ci(fm - dm); print("final - default", round(dd, 3), [round(l, 3), round(h, 3)])
s = (fm - dm).mean(1); print("scenes better/worse/tie", (s > 0).sum(), (s < 0).sum(), (s == 0).sum())
for tag in ["default", F]:
    fc, _ = arr(tag, "final_count"); mx, _ = arr(tag); g, _ = arr(tag, "ground_falls")
    print(tag[:20], "final<max %.3f" % (fc < mx).mean(), "mean final %.3f" % fc.mean(), "mean max %.3f" % mx.mean(),
          "ground eps", int((g > 0).sum()), "zero eps", int((mx == 0).sum()))
