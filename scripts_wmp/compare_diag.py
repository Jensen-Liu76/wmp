"""Paired comparison of diag_grasp.py runs (same scenes, same sample seed).
Metric: max tower height during the episode (= evaluate.py max_placed); also final count.
usage: python scripts_wmp/compare_diag.py BASE_DIR OTHER_DIR [OTHER_DIR ...]"""
import glob, sys
import numpy as np


def load(d):
    out = {}
    for f in glob.glob(f'{d}/ep_*_s*.npz'):
        z = np.load(f)
        out[int(f.split('ep_')[1].split('_')[0])] = (int(z['placed'].max()), int(z['final_placed']))
    return out


base = load(sys.argv[1])
rng = np.random.default_rng(0)
print(f'{sys.argv[1]}: n={len(base)} mean max {np.mean([v[0] for v in base.values()]):.3f}')
for d in sys.argv[2:]:
    o = load(d)
    s = sorted(set(base) & set(o))
    if not s:
        print(d, 'no common scenes'); continue
    a = np.array([base[k][0] for k in s]); b = np.array([o[k][0] for k in s])
    fa = np.array([base[k][1] for k in s]); fb = np.array([o[k][1] for k in s])
    diff = b-a
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    reach = ' '.join(f'>={k}:{np.mean(a >= k)*100:.0f}->{np.mean(b >= k)*100:.0f}%' for k in (1, 2, 3, 4))
    print(f'{d}: n={len(s)} max {a.mean():.3f} -> {b.mean():.3f}  diff {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] '
          f'| final {fa.mean():.3f} -> {fb.mean():.3f} | {reach} | better/worse/same {np.sum(diff > 0)}/{np.sum(diff < 0)}/{np.sum(diff == 0)}')
