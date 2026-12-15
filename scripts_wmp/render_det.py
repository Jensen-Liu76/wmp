"""Render scene 100035 (initial state + 20 seeded random steps) in one process and save the frames.
Repeated in separate processes to test whether EGL rendering is bit-reproducible.
usage: python render_det.py OUT.npz [offsamples]   (offsamples: override MSAA samples, default = model's)"""
import sys
import numpy as np
from assignment.training.data.task import StackTaskEnv, TaskConfig

seed = 100035
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
env.reset(('init', seed))
e = env.env
e.resolution = 128
if len(sys.argv) > 2:
    e.model.vis.quality.offsamples = int(sys.argv[2])
rng = np.random.default_rng(0)
frames = [np.concatenate(list(e.render()), axis=1)]
for t in range(20):
    env.step(rng.uniform(-.3, .3, 25).astype(np.float32))
    frames.append(np.concatenate(list(e.render()), axis=1))
again = np.concatenate(list(e.render()), axis=1)  # same state, same process, same renderer
np.savez(sys.argv[1], frames=np.array(frames), same_process_equal=np.array_equal(again, frames[-1]),
         offsamples=e.model.vis.quality.offsamples)
