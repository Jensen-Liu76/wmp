"""What about the grasp (measured right after lift-off) predicts a later slip / failed tower placement?
usage: python scripts_wmp/grasp_quality.py PLANNER_DIR SCRIPTED_DIR"""
import sys
import numpy as np
sys.path.insert(0, 'scripts_wmp')
from analyze_diag import load, auc
from release_analysis import releases


def rows(eps):
    out = []
    for d in eps:
        rel = releases(d)
        for e, r in zip(d['events'], rel):
            i, s, k = e['obj'], e['start'], e['k']
            T = len(d['step'])
            end = e['end']-1
            while end+1 < T and d['hand'][end+1, i] > 0:
                end += 1
            rz = lambda t: d['pos'][t, i, 2]-d['wrist'][t, 2]
            dxy = d['pos'][k, i, :2]-d['wrist'][k, :2]
            out.append(dict(level=e['placed_before'], ok=e['success'], h=float(d['size'][i, 2]),
                            tilt_lift=e['tilt'], tilt_rel=r['tilt'], tilt_gain=r['tilt']-e['tilt'],
                            contacts=float(d['hand'][k, i]), dz=rz(k), dxy=float(np.linalg.norm(dxy)),
                            sag=(rz(k)-rz(end))*100, gap=r['gap'], xy=r['xy'], hold=end-s))
    return out


def buckets(R, key, edges, label=None):
    v = np.array([r[key] for r in R]); ok = np.array([r['ok'] for r in R]); g = np.array([r['gap'] for r in R])
    parts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (v >= lo) & (v < hi)
        if m.sum():
            parts.append(f'[{lo:g},{hi:g}) n={m.sum()} ok {ok[m].mean()*100:.0f}% midair {np.mean(g[m] > 3)*100:.0f}%')
    print(f'  {label or key:18s} ' + ' | '.join(parts))


def main():
    P = rows(load(sys.argv[1], 'ep_*_s*.npz'))
    S = rows(load(sys.argv[2], 'ep_*_scripted.npz'))
    for name, R in (('planner', P), ('scripted', S)):
        T = [r for r in R if r['level'] >= 1]
        print(f'\n== {name}: tower attempts n={len(T)} success {np.mean([r["ok"] for r in T])*100:.0f}%')
        for key in ('tilt_lift', 'tilt_rel', 'tilt_gain', 'contacts', 'dxy', 'sag', 'hold'):
            v = np.array([r[key] for r in T])
            print(f'  {key:10s} p10 {np.percentile(v, 10):7.3f} p50 {np.median(v):7.3f} p90 {np.percentile(v, 90):7.3f}')
        for h in (.055, .085):
            v = np.array([r['dz'] for r in T if abs(r['h']-h) < .01])
            if len(v):
                print(f'  dz (h={h*100:.1f}cm) p10 {np.percentile(v, 10)*100:.1f} p50 {np.median(v)*100:.1f} p90 {np.percentile(v, 90)*100:.1f} cm')
    T = [r for r in P if r['level'] >= 1]
    ok = np.array([r['ok'] for r in T]); mid = np.array([r['gap'] > 3 for r in T])
    print('\n== planner tower attempts: success / mid-air loss by grasp feature (measured at lift)')
    buckets(T, 'tilt_lift', [0, 5, 10, 15, 90])
    buckets(T, 'contacts', [0, 3, 5, 8, 99])
    buckets(T, 'dxy', [0, .01, .02, .03, 1])
    for h in (.055, .085):
        H = [r for r in T if abs(r['h']-h) < .01]
        med = np.median([r['dz'] for r in S if abs(r['h']-h) < .01])
        for r in H:
            r['dz_dev'] = (r['dz']-med)*100
    buckets(T, 'dz_dev', [-99, -2, -1, 0, 1, 2, 99], 'dz - scripted (cm)')
    buckets(T, 'sag', [-99, -1, 1, 3, 99], 'sag lift->release')
    buckets(T, 'tilt_gain', [-99, 5, 15, 99], 'tilt gain lift->rel')
    print('  AUC for failure (higher = more failure-prone):')
    for key, sgn in (('tilt_lift', 1), ('contacts', -1), ('dxy', 1), ('dz_dev', 1)):
        v = sgn*np.array([r[key] for r in T])
        print(f'    {key:10s} fail AUC {auc(v, ~ok):.2f}  mid-air AUC {auc(v, mid):.2f}')
    v = np.array([abs(r['dz_dev']) for r in T])
    print(f'    |dz_dev|   fail AUC {auc(v, ~ok):.2f}  mid-air AUC {auc(v, mid):.2f}')


if __name__ == '__main__':
    main()
