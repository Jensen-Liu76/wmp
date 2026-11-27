"""High releases vs set-downs: tilt, hand contacts, sag of box in hand, wrist speed, finger closure."""
import sys
import numpy as np
sys.path.insert(0, 'scripts_wmp')
from analyze_diag import load

for name, dirn in (('planner diag1', 'results/diag1'), ('calibration', '/tmp/liu76_cal')):
    rows = []
    for d in load(dirn, 'ep_*_s*.npz'):
        for e in d['events']:
            i, s, t = e['obj'], e['start'], e['end']; k = t-1
            others = [j for j in range(len(d['rest_z'])) if j != i and np.linalg.norm(d['pos'][k, j, :2]-d['pos'][k, i, :2]) < .05]
            top = max([d['pos'][k, j, 2]+d['size'][j, 2]/2 for j in others], default=0.)
            gap = d['pos'][k, i, 2]-d['size'][i, 2]/2-top
            hc = d['hand'][max(s, k-6):k+1, i]
            wv = np.linalg.norm(np.diff(d['wrist'][max(s, k-3):k+1], axis=0), axis=1).mean() if k-s > 2 else np.nan
            j0 = min(s+5, k)
            sag = ((d['pos'][j0, i, 2]-d['wrist'][j0, 2])-(d['pos'][k, i, 2]-d['wrist'][k, 2]))*100
            clo = np.linalg.norm(d['ftrue'][k]-d['ftrue'][0]) if 'ftrue' in d else np.nan
            clo_hold = np.linalg.norm(d['ftrue'][j0]-d['ftrue'][0]) if 'ftrue' in d else np.nan
            rows.append(dict(gap=gap, ok=e['success'], tl=e['tilt'], tr=d['tilt_deg'][k, i], tm=e['tilt_max'],
                             h0=hc[0], h1=hc[-1], sag=sag, wv=wv*1000, clo=clo, clo_hold=clo_hold))
    for lab, m in (('high release (gap>2cm)', lambda r: r['gap'] > .02), ('set-down (gap<=2cm)', lambda r: r['gap'] <= .02)):
        R = [r for r in rows if m(r)]
        if not R:
            continue
        f = lambda k: np.nanmedian([r[k] for r in R])
        print(f'{name} | {lab}: n={len(R)} success {np.mean([r["ok"] for r in R])*100:.0f}% | '
              f'tilt lift {f("tl"):.1f} -> release {f("tr"):.1f} (max {f("tm"):.1f}) | '
              f'hand contacts {f("h0"):.0f} -> {f("h1"):.0f} | box sag in hand {f("sag"):.1f}cm | '
              f'wrist {f("wv"):.1f}mm/step | finger closure hold {f("clo_hold"):.2f} -> release {f("clo"):.2f}')
