"""Calibrate the release gate from diag_grasp.py runs with "trace": true (gate off).

trace columns per replan (= per block): closure, frac_opening, opening[best], opening[chosen], veto.
usage: python scripts_wmp/gate_calib.py DIR
"""
import glob, sys
import numpy as np
sys.path.insert(0, 'scripts_wmp')
from analyze_diag import events

GOAL = np.array([.16, 0.])
eps = []
for f in sorted(glob.glob(f'{sys.argv[1]}/ep_*_s*.npz')):
    d = dict(np.load(f)); d['events'] = events(d); eps.append(d)

clo_hold, clo_free, op_transport, rel = [], [], [], []
for d in eps:
    tr = d['trace']; T = min(len(tr), len(d['step']))
    held = (d['hand'][:T] > 0) & (d['table'][:T] == 0) & (d['pos'][:T, :, 2]-d['rest_z'] > .02)
    anyheld = held.any(1); free = (d['hand'][:T] == 0).all(1)
    clo_hold += list(tr[:T][anyheld, 0]); clo_free += list(tr[:T][free, 0])
    for e in d['events']:
        i, s, t = e['obj'], e['start'], min(e['end'], T)
        if t-s > 8:
            op_transport += list(tr[s:t-4, 2])
        k = t-1
        others = [j for j in range(len(d['rest_z'])) if j != i and np.linalg.norm(d['pos'][k, j, :2]-d['pos'][k, i, :2]) < .05]
        top = max([d['pos'][k, j, 2]+d['size'][j, 2]/2 for j in others], default=0.)
        gap = d['pos'][k, i, 2]-d['size'][i, 2]/2-top
        xy = np.linalg.norm(d['pos'][k, i, :2]-GOAL)
        w = tr[max(k-2, 0):min(k+2, T)]  # replans around the release
        rel.append((gap, xy, e['success'], w[:, 1].max(), w[:, 2].max(), w[:, 0].mean()))
q = lambda a, p: np.percentile(a, p)
print(f'episodes {len(eps)}, mean max_placed {np.mean([d["placed"].max() for d in eps]):.2f}')
print(f'closure while holding: p5 {q(clo_hold, 5):.2f} p50 {q(clo_hold, 50):.2f} | hand free: p50 {q(clo_free, 50):.2f} p95 {q(clo_free, 95):.2f}')
print(f'opening of chosen candidate mid-transport: p50 {q(op_transport, 50):.2f} p95 {q(op_transport, 95):.2f} p99 {q(op_transport, 99):.2f}')
R = np.array(rel, float)
print(f'release events: {len(R)}')
for name, m in (('early/high release (gap>2cm)', R[:, 0] > .02), ('set-down release (gap<=2cm)', R[:, 0] <= .02)):
    if m.sum():
        print(f'  {name}: n={m.sum()}  success {R[m, 2].mean()*100:.0f}%  frac-opening max p50 {np.median(R[m, 3]):.2f}'
              f'  (<0.5 in {np.mean(R[m, 3] < .5)*100:.0f}%)  chosen opening max p50 {np.median(R[m, 4]):.2f}  closure {np.median(R[m, 5]):.2f}')
