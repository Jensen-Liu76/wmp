"""Summarize render_det2.py outputs: variability within a process (K renders) and across processes,
and whether the varying pixels are edge pixels (where MSAA changes the value vs no MSAA).
usage: python render_cmp2.py LABEL EDGE_REF.npz(offsamples=0 run or '-') run1.npz run2.npz ..."""
import sys
import numpy as np

runs = [np.load(f)['frames'].astype(np.float64) for f in sys.argv[3:]]
allf = np.concatenate(runs)  # (P*K, H, W[, C])
var = allf.max(0) != allf.min(0)
if var.ndim == 3:
    var = var.any(-1)
within = [int(((r.max(0) != r.min(0)).reshape(r.shape[1], r.shape[2], -1).any(-1)).sum()) for r in runs]
across = int(((np.stack([r[0] for r in runs]).max(0) != np.stack([r[0] for r in runs]).min(0))
              .reshape(runs[0].shape[1], runs[0].shape[2], -1).any(-1)).sum())
msg = (f'{sys.argv[1]:34s} varying pixels: {int(var.sum()):4d} | within one process (8 renders) {within} | '
       f'across processes (1st render) {across} | max spread {float((allf.max(0)-allf.min(0)).max()):.3g}')
if sys.argv[2] != '-' and var.any():
    ref = np.load(sys.argv[2])['frames'][0].astype(np.float64)
    edge = (np.abs(runs[0][0]-ref) > 0)
    edge = edge.any(-1) if edge.ndim == 3 else edge
    msg += f' | on MSAA edge pixels: {int((var & edge).sum())}/{int(var.sum())} (edge pixels are {edge.mean()*100:.1f}% of image)'
print(msg)
