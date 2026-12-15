"""Narrow down MSAA render nondeterminism. Renders the initial state of scene 100035 K times in one
process (same renderer) under one setting and saves all K frames.
usage: python render_det2.py OUT.npz OFFSAMPLES [off_flags] [depth|pad_hidden|pad_opaque|pad_lift]
  off_flags: comma list of mjtRndFlag names to disable, e.g. SHADOW,REFLECTION,SKYBOX (or '-')
  depth: render the depth buffer instead of RGB"""
import sys
import numpy as np
import mujoco
from assignment.training.data.task import StackTaskEnv, TaskConfig
from cube_pick.env import CAMERAS

K = 8
seed = 100035
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
env.reset(('init', seed))
e = env.env
e.model.vis.quality.offsamples = int(sys.argv[2])
r = mujoco.Renderer(e.model, height=128, width=128)
flags = [] if len(sys.argv) < 4 or sys.argv[3] == '-' else sys.argv[3].split(',')
mode = sys.argv[4] if len(sys.argv) > 4 else ''
depth = mode == 'depth'
opt = mujoco.MjvOption()
if mode == 'pad_hidden':
    opt.sitegroup[0] = 0
elif mode == 'pad_opaque':
    e.model.site_rgba[0, 3] = 1.
elif mode == 'pad_lift':
    e.model.site_pos[0, 2] += .005
if depth:
    r.enable_depth_rendering()
out = []
for _ in range(K):
    views = []
    for cam in CAMERAS:
        r.update_scene(e.data, camera=cam, scene_option=opt)
        for f in flags:
            r.scene.flags[getattr(mujoco.mjtRndFlag, f'mjRND_{f}')] = 0
        views.append(r.render().copy())
    out.append(np.concatenate(views, axis=1))
np.savez(sys.argv[1], frames=np.array(out))
