"""Commanded finger closure (known exactly to the planner) vs grasp firmness and tower success.
Closure = L2 distance of the commanded finger targets from the open pose (radians).
usage: python scripts_wmp/grasp_closure.py PLANNER_DIR SCRIPTED_DIR [REF_DIR]
REF_DIR (optional): an earlier run of the same config; compares final placed per scene."""
import glob, sys
import numpy as np
sys.path.insert(0, 'scripts_wmp')
from analyze_diag import load, auc
from release_analysis import releases


def rows(eps):
    out = []
    for d in eps:
        clo = np.linalg.norm(d['ftrue']-d['ftrue'][0], axis=1)
        for e, r in zip(d['events'], releases(d)):
            i, s, k = e['obj'], e['start'], e['k']
            T = len(clo)
            # closure 3 blocks after lift-off vs its max over the 10 blocks before lift-off
            out.append(dict(level=e['placed_before'], ok=e['success'], h=float(d['size'][i, 2]), mid=r['gap'] > 3,
                            clo=clo[min(s+3, T-1)], clo_pre=clo[max(s-10, 0):s+1].max(), clo_min=clo[s:e['end']].min(),
                            loosen=clo[min(s+3, T-1)]-clo[s:max(e['end']-3, s+4)].min(),
                            contacts=float(d['hand'][k, i]), tilt=e['tilt'], tilt_rel=r['tilt'],
                            wz_pre=(d['wtgt'][s, 2]-d['wtgt'][max(s-3, 0), 2])*100 if 'wtgt' in d else np.nan,
                            hold=e['end']-s))
    return out


def show(R, key, edges, lab=None):
    v = np.array([r[key] for r in R]); ok = np.array([r['ok'] for r in R]); mid = np.array([r['mid'] for r in R])
    parts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (v >= lo) & (v < hi)
        if m.sum():
            parts.append(f'[{lo:g},{hi:g}) n={m.sum()} ok {ok[m].mean()*100:.0f}% mid-air {mid[m].mean()*100:.0f}%')
    print(f'  {lab or key:14s} ' + ' | '.join(parts))


def main():
    P = load(sys.argv[1], 'ep_*_s*.npz')
    S = load(sys.argv[2], 'ep_*_scripted.npz')
    if len(sys.argv) > 3:
        ref = {int(f.split('ep_')[1].split('_')[0]): int(np.load(f)['final_placed'])
               for f in glob.glob(f'{sys.argv[3]}/ep_*_s*.npz')}
        same = [int(d['final_placed']) == ref.get(d['scene'], -1) for d in P if d['scene'] in ref]
        print(f'reproduction vs {sys.argv[3]}: {sum(same)}/{len(same)} scenes identical final placed; '
              f'mean {np.mean([int(d["final_placed"]) for d in P]):.3f} vs {np.mean(list(ref.values())):.3f}')
    for name, eps in (('planner', P), ('scripted', S)):
        R = rows(eps); T = [r for r in R if r['level'] >= 1]
        print(f'\n== {name}: {len(eps)} episodes, tower attempts n={len(T)} success {np.mean([r["ok"] for r in T])*100:.0f}%')
        for h in (.055, .085):
            H = [r for r in R if abs(r['h']-h) < .01]
            if not H:
                continue
            c = np.array([r['clo'] for r in H]); n = np.array([r['contacts'] for r in H])
            print(f'  box {h*100:.1f}cm (all levels n={len(H)}): closure@lift+3 p10 {np.percentile(c, 10):.2f} p50 {np.median(c):.2f} '
                  f'p90 {np.percentile(c, 90):.2f} | contacts p50 {np.median(n):.0f} | corr(closure, contacts) {np.corrcoef(c, n)[0, 1]:.2f}')
        if name == 'planner':
            for h in (.055, .085):
                H = [r for r in T if abs(r['h']-h) < .01]
                print(f'  -- towers, box {h*100:.1f}cm')
                show(H, 'clo', [0, 1.2, 1.6, 1.8, 2.0, 2.2, 9], 'closure')
            show(T, 'contacts', [0, 10, 14, 18, 22, 99])
            show(T, 'loosen', [-9, .05, .2, 9], 'loosen in hold')
            show(T, 'wz_pre', [-99, -.5, .5, 99], 'wrist z pre-lift')
            ok = np.array([r['ok'] for r in T]); mid = np.array([r['mid'] for r in T])
            for key, sgn in (('clo', -1), ('contacts', -1), ('loosen', 1), ('tilt', 1)):
                v = sgn*np.array([r[key] for r in T])
                print(f'  {key:9s} fail AUC {auc(v, ~ok):.2f}  mid-air AUC {auc(v, mid):.2f}')


if __name__ == '__main__':
    main()
