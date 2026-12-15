"""Compare repeated render_det.py outputs.  usage: python render_cmp.py LABEL file1.npz file2.npz ..."""
import sys
import numpy as np

R = [np.load(f) for f in sys.argv[2:]]
F = [r['frames'].astype(int) for r in R]
diffs = [(np.abs(F[0]-f) > 0).any(-1) for f in F[1:]]  # (21, 128, 256) per run vs run 0
npx = [int(d.sum()) for d in diffs]
maxv = max(int(np.abs(F[0]-f).max()) for f in F[1:])
same = sum(n == 0 for n in npx)
print(f'{sys.argv[1]:28s} offsamples={int(R[0]["offsamples"])} | runs identical to run 0: {same}/{len(npx)} | '
      f'differing pixels per run (over 21 frames x 32768 px): {npx} | max value diff {maxv} | '
      f'same-process re-render equal: {all(bool(r["same_process_equal"]) for r in R)}')
