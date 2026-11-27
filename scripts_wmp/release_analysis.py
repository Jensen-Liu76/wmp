"""Release state measured at the last block with hand contact (not the last 'held' block),
split into box-on-pad (first box) and box-on-tower placements; planner vs scripted.
usage: python scripts_wmp/release_analysis.py PLANNER_DIR SCRIPTED_DIR"""
import sys
import numpy as np
sys.path.insert(0, 'scripts_wmp')
from analyze_diag import load

GOAL = np.array([.16, 0.])


def releases(d):
    out = []
    T = len(d['step'])
    for e in d['events']:
        i = e['obj']
        k = e['end']-1
        while k+1 < T and d['hand'][k+1, i] > 0:
            k += 1  # extend to the last block the hand still touches the box
        below = [j for j in range(len(d['rest_z'])) if j != i
                 and np.linalg.norm(d['pos'][k, j, :2]-d['pos'][k, i, :2]) < .05
                 and d['pos'][k, j, 2] < d['pos'][k, i, 2]]
        if below:
            j = max(below, key=lambda j: d['pos'][k, j, 2])
            top, xy = d['pos'][k, j, 2]+d['size'][j, 2]/2, np.linalg.norm(d['pos'][k, i, :2]-d['pos'][k, j, :2])
        else:
            top, xy = 0., np.linalg.norm(d['pos'][k, i, :2]-GOAL)
        gap = d['pos'][k, i, 2]-d['size'][i, 2]/2-top
        out.append(dict(level=e['placed_before'], gap=gap*100, xy=xy*100, tilt=d['tilt_deg'][k, i], ok=e['success'],
                        on_box=bool(below)))
    return out



def main():
    for name, dirn, pat in (('planner', sys.argv[1], 'ep_*_s*.npz'), ('scripted', sys.argv[2], 'ep_*_scripted.npz')):
        R = [r for d in load(dirn, pat) for r in releases(d)]
        for lab, sel in (('box 1 (onto pad)', lambda r: r['level'] == 0), ('boxes 2-4 (onto tower)', lambda r: r['level'] >= 1)):
            S = [r for r in R if sel(r)]
            g, x, t, ok = (np.array([r[k] for r in S]) for k in ('gap', 'xy', 'tilt', 'ok'))
            print(f'{name:8s} {lab:22s} n={len(S):3d} success {ok.mean()*100:3.0f}% | gap at last contact cm: '
                  f'p50 {np.median(g):5.1f} p75 {np.percentile(g, 75):5.1f} p90 {np.percentile(g, 90):5.1f} | '
                  f'xy offset cm p50 {np.median(x):4.1f} p90 {np.percentile(x, 90):4.1f} | tilt p50 {np.median(t):4.1f}')
            if name == 'planner' and lab.startswith('boxes'):
                for lo, hi in ((-9, 1), (1, 3), (3, 99)):
                    m = (g >= lo) & (g < hi)
                    if m.sum():
                        print(f'           gap {lo:>2}..{hi:<2}cm: n={m.sum():3d} success {ok[m].mean()*100:3.0f}%')
                for lo, hi in ((0, 1.5), (1.5, 3), (3, 99)):
                    m = (x >= lo) & (x < hi)
                    if m.sum():
                        print(f'           xy {lo}..{hi}cm: n={m.sum():3d} success {ok[m].mean()*100:3.0f}%')
                for lo, hi in ((0, 10), (10, 20), (20, 90)):
                    m = (t >= lo) & (t < hi)
                    if m.sum():
                        print(f'           tilt at release {lo}..{hi}: n={m.sum():3d} success {ok[m].mean()*100:3.0f}%')


if __name__ == '__main__':
    main()
