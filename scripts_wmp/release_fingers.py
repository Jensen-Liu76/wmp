"""For tower placements in a trace run (has ftrue): finger closure and contacts around the last hand contact."""
import sys
import numpy as np
sys.path.insert(0, 'scripts_wmp')
from analyze_diag import load
from release_analysis import releases

for d in load(sys.argv[1], 'ep_*_s*.npz'):
    T = len(d['step'])
    for e, r in zip(d['events'], releases(d)):
        if r['level'] < 1:
            continue
        i, k = e['obj'], e['end']-1
        while k+1 < T and d['hand'][k+1, i] > 0:
            k += 1
        c = lambda t: np.linalg.norm(d['ftrue'][t]-d['ftrue'][0])
        kind = 'MID-AIR' if r['gap'] > 3 else 'set-down'
        print(f"{kind:8s} scene {d['scene']} box {r['level']+1} gap {r['gap']:5.1f}cm xy {r['xy']:5.1f}cm ok {int(r['ok'])} | "
              f"closure hold {c(min(e['start']+5, k)):.2f} -> 3 blocks before {c(max(k-3, 0)):.2f} -> last contact {c(k):.2f} | "
              f"hand contacts {d['hand'][max(k-3, 0):k+1, i].tolist()} | wrist dz last 3 blocks {(d['wrist'][k, 2]-d['wrist'][max(k-3, 0), 2])*100:+.1f}cm "
              f"| tilt {d['tilt_deg'][k, i]:.0f}")
