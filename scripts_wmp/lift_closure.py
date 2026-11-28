"""Finger closure and wrist motion around lift-off (needs ftrue in the logs).
usage: python scripts_wmp/lift_closure.py DIR [pattern]"""
import sys
import numpy as np
sys.path.insert(0, 'scripts_wmp')
from analyze_diag import load
from release_analysis import releases

pat = sys.argv[2] if len(sys.argv) > 2 else 'ep_*_s*.npz'
for d in load(sys.argv[1], pat):
    f0 = d['ftrue'][0]
    clo = np.linalg.norm(d['ftrue']-f0, axis=1)
    for e, r in zip(d['events'], releases(d)):
        s, i = e['start'], e['obj']
        pre = clo[max(s-6, 0):s+1]
        post = clo[s+1:s+8]
        c = d['hand'][max(s-2, 0):s+6, i]
        wz = np.diff(d['wrist'][s:s+4, 2]).mean()*1000
        print(f"scene {d['scene']} lvl {e['placed_before']} ok {int(e['success'])} gap {r['gap']:5.1f} "
              f"contacts {' '.join(f'{x:.0f}' for x in c)} | closure pre {' '.join(f'{x:.2f}' for x in pre)} "
              f"| post {' '.join(f'{x:.2f}' for x in post)} | wrist dz {wz:.1f}mm/blk")
