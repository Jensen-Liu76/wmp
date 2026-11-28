"""Fit a linear decoder from the frame latent (raw encoder output, 192-d) to the commanded wrist
target (xyz, m). Labels are the agent's own commanded wrist targets (what its actions integrate
to), not scene state. Ridge regression on standardized latents; saves z -> z@W + b.

usage: python scripts_wmp/fit_wrist_decoder.py DIAG_DIR OUT.npz [lam]
"""
import glob, sys
import numpy as np

lam = float(sys.argv[3]) if len(sys.argv) > 3 else 10.
X, Y, G = [], [], []
for f in sorted(glob.glob(f'{sys.argv[1]}/ep_*_s*.npz')):
    d = np.load(f)
    X.append(d['latent'].astype(np.float64)); Y.append(d['wtgt'].astype(np.float64))
    G.append(np.full(len(d['wtgt']), int(f.split('ep_')[1].split('_')[0])))
X, Y, G = np.concatenate(X), np.concatenate(Y), np.concatenate(G)


def fit(X, Y):
    mu, sd = X.mean(0), X.std(0)+1e-6
    A = (X-mu)/sd
    w = np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]), A.T@(Y-Y.mean(0)))
    W = w/sd[:, None]
    return W, Y.mean(0)-mu@W


# held-out check: 5 folds by scene
ug = np.unique(G); rng = np.random.default_rng(0); rng.shuffle(ug)
err = np.zeros_like(Y)
for k in range(5):
    te = np.isin(G, ug[k::5])
    W, b = fit(X[~te], Y[~te])
    err[te] = X[te]@W+b-Y[te]
a = np.abs(err)*100
print(f'samples {len(X)}, scenes {len(ug)}; held-out |error| cm: p50 {np.median(a, 0).round(2)} p90 {np.percentile(a, 90, 0).round(2)}')
W, b = fit(X, Y)
np.savez(sys.argv[2], W=W.astype(np.float32), b=b.astype(np.float32), lam=lam, n=len(X))
print('saved', sys.argv[2])
