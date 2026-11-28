"""Paired per-scene comparison of evaluate JSONs against a reference run (same scenes).
usage: python scripts_wmp/rsi/compare.py REF.json NEW.json [NEW.json ...]
A path may also be a directory: every *.json in it is used (for REF the dir must hold exactly one)."""
import json, sys
from pathlib import Path
import numpy as np


def files(p):
    p = Path(p)
    return sorted(p.glob('*.json')) if p.is_dir() else [p]


def load(f):
    d = json.loads(Path(f).read_text())
    return d['config'], {e['scene_seed']: e for e in d['episodes']}


ref_f = files(sys.argv[1])
assert len(ref_f) == 1, f'reference must be one JSON, got {ref_f}'
rc, R = load(ref_f[0])
rng = np.random.default_rng(0)
print(f'reference {rc}: n {len(R)}  mean max_placed {np.mean([e["max_placed"] for e in R.values()]):.3f}  '
      f'final {np.mean([e["final_count"] for e in R.values()]):.3f}')
for a in sys.argv[2:]:
    for f in files(a):
        c, E = load(f)
        s = sorted(set(R) & set(E))
        if len(s) < len(R):
            print(f'  WARNING {f.name}: only {len(s)}/{len(R)} shared scenes')
        dm = np.array([E[k]['max_placed']-R[k]['max_placed'] for k in s], float)
        df = np.array([E[k]['final_count']-R[k]['final_count'] for k in s], float)
        bs = rng.choice(dm, (10000, len(dm))).mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        mx = np.mean([E[k]['max_placed'] for k in s])
        sec = np.mean([E[k]['seconds'] for k in s])
        print(f'{json.dumps(c)}\n  max {mx:.3f}  diff {dm.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  P(diff>0) {np.mean(bs > 0):.2f}  '
              f'final diff {df.mean():+.3f}  w/t/l {int((dm > 0).sum())}/{int((dm == 0).sum())}/{int((dm < 0).sum())}  '
              f'sec/ep {sec:.0f}')
