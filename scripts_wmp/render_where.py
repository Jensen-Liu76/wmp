"""Which geoms / materials do the varying pixels belong to? Renders the segmentation (deterministic
ids, no MSAA) and lists the geoms under pixels that vary across the given runs.
usage: python render_where.py run1.npz run2.npz ..."""
import sys, collections
import numpy as np
import mujoco
from assignment.training.data.task import StackTaskEnv, TaskConfig
from cube_pick.env import CAMERAS

runs = np.concatenate([np.load(f)['frames'].astype(int) for f in sys.argv[1:]])
var = (runs.max(0) != runs.min(0)).any(-1)
seed = 100035
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
env.reset(('init', seed))
e = env.env
e.model.vis.quality.offsamples = 0
r = mujoco.Renderer(e.model, height=128, width=128)
r.enable_segmentation_rendering()
seg = []
for cam in CAMERAS:
    r.update_scene(e.data, camera=cam)
    seg.append(r.render().copy())
seg = np.concatenate(seg, axis=1)  # (128, 256, 2): objid, objtype
m = e.model
cnt = collections.Counter()
for y, x in zip(*np.nonzero(var)):
    oid, otype = seg[y, x]
    if otype == mujoco.mjtObj.mjOBJ_GEOM and oid >= 0:
        g = m.geom(oid)
        mat = m.material(g.matid[0]).name if g.matid[0] >= 0 else '-'
        tex = (m.mat_texid[g.matid[0]] >= 0).any() if g.matid[0] >= 0 else False
        cnt[(g.name or f'geom{oid}', f'body={m.body(g.bodyid[0]).name}', f'mat={mat}', f'textured={bool(tex)}',
             f'rgba_alpha={m.geom_rgba[oid][3] if g.matid[0] < 0 else m.mat_rgba[g.matid[0]][3]:.2f}')] += 1
    else:
        cnt[(f'objtype={otype}', f'id={oid}')] += 1
print(f'varying pixels: {int(var.sum())}; rows {sorted(set(np.nonzero(var)[0].tolist()))[:12]}')
for k, v in cnt.most_common():
    print(v, k)
vals = runs[:, var]  # (N, npx, 3)
print('example pixel values across renders:', [sorted({tuple(p) for p in vals[:, i]}) for i in range(min(3, vals.shape[1]))])
