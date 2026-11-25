"""Analyze grasp diagnostic logs (diag_grasp.py / diag_scripted.py).

usage: python scripts_wmp/analyze_diag.py PLANNER_DIR SCRIPTED_DIR
Prints (1) tilt of held boxes, planner vs scripted, (2) placement success vs tilt,
(3) where tilt comes from (grasp height offset), (4) whether tilt is detectable from the
agent's frame latent (linear probe, scene-grouped cross-validation).
"""
import glob, sys
import numpy as np

LIFT_K = 6  # judge tilt at the 6th lifted block (~30 control steps after lift-off)


def events(d):
    """Hold events: contiguous blocks where a box is in the hand, off the table, >2cm above rest."""
    held = (d['hand'] > 0) & (d['table'] == 0) & (d['pos'][:, :, 2]-d['rest_z'] > .02)
    T, n = held.shape
    out = []
    for i in range(n):
        t = 0
        while t < T:
            if not held[t, i]:
                t += 1
                continue
            s = t
            while t < T and (held[t, i] or (d['hand'][t, i] > 0 and t+1 < T and held[t+1, i])):
                t += 1
            if t-s < 3:
                continue
            k = min(s+LIFT_K-1, t-1)
            before = d['placed'][s]
            after = d['placed'][min(t+30, T-1)]
            ev = dict(obj=i, start=s, end=t, tilt=d['tilt_deg'][k, i], tilt_max=d['tilt_deg'][s:t, i].max(),
                      tilt_release=d['tilt_deg'][t-1, i], placed_before=int(before), success=bool(after > before),
                      height=float(d['size'][i, 2]), material=str(d['material'][i]),
                      dz=float(d['pos'][k, i, 2]-d['wrist'][k, 2]),
                      dxy=d['pos'][k, i, :2]-d['wrist'][k, :2], k=k)
            out.append(ev)
    return out


def load(dirname, pattern):
    eps = []
    for f in sorted(glob.glob(f'{dirname}/{pattern}')):
        d = dict(np.load(f))
        d['scene'] = int(f.split('ep_')[1].split('_')[0])
        d['events'] = events(d)
        eps.append(d)
    return eps


def auc(score, label):
    order = np.argsort(score)
    r = np.empty(len(score)); r[order] = np.arange(1, len(score)+1)
    pos = label.astype(bool)
    return (r[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum())


def ridge_cv(X, y, groups, lam=10., folds=5):
    pred = np.zeros(len(y))
    ug = np.unique(groups)
    rng = np.random.default_rng(0); rng.shuffle(ug)
    for f in range(folds):
        test = np.isin(groups, ug[f::folds])
        mu, sd = X[~test].mean(0), X[~test].std(0)+1e-6
        A = (X[~test]-mu)/sd
        w = np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]), A.T@(y[~test]-y[~test].mean()))
        pred[test] = (X[test]-mu)/sd@w+y[~test].mean()
    return pred


def main():
    P = load(sys.argv[1], 'ep_*_s*.npz')
    S = load(sys.argv[2], 'ep_*_scripted.npz') if len(sys.argv) > 2 else []
    for name, eps in (('planner', P), ('scripted', S)):
        ev = [e for d in eps for e in d['events']]
        if not ev:
            continue
        t = np.array([e['tilt'] for e in ev]); ok = np.array([e['success'] for e in ev])
        print(f'\n== {name}: {len(eps)} episodes, {len(ev)} hold events, mean max_placed {np.mean([d["placed"].max() for d in eps]):.2f}')
        print(f'tilt at lift (deg): median {np.median(t):.1f}  p75 {np.percentile(t, 75):.1f}  p90 {np.percentile(t, 90):.1f}  '
              f'>10deg {np.mean(t > 10)*100:.0f}%  >15deg {np.mean(t > 15)*100:.0f}%')
        print('placement success by tilt at lift:')
        for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 90)):
            m = (t >= lo) & (t < hi)
            if m.sum():
                print(f'  {lo:2d}-{hi:2d} deg: n={m.sum():4d}  success {ok[m].mean()*100:5.1f}%')
        for k in (0, 1, 2, 3):
            m = np.array([e['placed_before'] == k for e in ev])
            if m.sum():
                print(f'  attempt at box {k+1}: n={m.sum():4d}  median tilt {np.median(t[m]):.1f}  success {ok[m].mean()*100:.0f}%'
                      f'  | tilt<10: {ok[m & (t < 10)].mean()*100 if (m & (t < 10)).sum() else float("nan"):.0f}%'
                      f'  tilt>=10: {ok[m & (t >= 10)].mean()*100 if (m & (t >= 10)).sum() else float("nan"):.0f}%')
        for h in sorted({e['height'] for e in ev}):
            m = np.array([e['height'] == h for e in ev])
            dz = np.array([e['dz'] for e in ev])[m]
            print(f'  box height {h*100:.1f}cm: n={m.sum()}  median tilt {np.median(t[m]):.1f}  '
                  f'box-centre minus wrist z: median {np.median(dz)*100:.1f}cm  (IQR {np.percentile(dz, 25)*100:.1f}..{np.percentile(dz, 75)*100:.1f})')
        for mat in sorted({e['material'] for e in ev}):
            m = np.array([e['material'] == mat for e in ev])
            print(f'  material {mat}: n={m.sum()}  median tilt {np.median(t[m]):.1f}  success {ok[m].mean()*100:.0f}%')
    # Detectability from the agent's own observation latent.
    ev = [(d, e) for d in P for e in d['events']]
    if ev and 'latent' in P[0]:
        print('\n== detectability of tilt from the frame latent (ridge probe, 5-fold by scene)')
        tilt = np.array([e['tilt'] for _, e in ev]); groups = np.array([d['scene'] for d, _ in ev])
        mats = sorted({e['material'] for _, e in ev})
        B = np.array([[e['height'] > .07, e['placed_before']]+[e['material'] == m for m in mats] for _, e in ev], np.float32)
        pb = ridge_cv(B, tilt, groups, lam=1.)
        print(f'  baseline (box height, material, stack level only): corr {np.corrcoef(pb, tilt)[0, 1]:.2f}  '
              f'AUC tilt>10: {auc(pb, tilt > 10):.2f}  AUC tilt>15: {auc(pb, tilt > 15):.2f}')
        for k_off in (0, 2, 5):
            X = np.stack([d['latent'][min(e['start']+k_off, e['end']-1)].astype(np.float32) for d, e in ev])
            pred = ridge_cv(X, tilt, groups)
            r = np.corrcoef(pred, tilt)[0, 1]
            print(f'  latent at lift block +{k_off}: corr(pred, true tilt) {r:.2f}  '
                  f'AUC tilt>10: {auc(pred, tilt > 10):.2f}  AUC tilt>15: {auc(pred, tilt > 15):.2f}')
            ok = np.array([e['success'] for _, e in ev])
            pred_s = ridge_cv(X, ok.astype(float), groups)
            print(f'      same latent -> placement success: AUC {auc(pred_s, ok):.2f}')


if __name__ == '__main__':
    main()
