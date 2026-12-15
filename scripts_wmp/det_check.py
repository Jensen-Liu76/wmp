"""Which step is non-deterministic? Run twice (separate processes) and diff the saved outputs.
usage: python det_check.py OUT.npz"""
import sys
import numpy as np
import torch
from assignment.training.planning import evaluate as ev
from assignment.training.data.task import StackTaskEnv, TaskConfig

seed = 100035
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
env.reset(('init', seed))
env.env.resolution = 128
frame = np.concatenate(list(env.env.render()), axis=1)
frame2 = np.concatenate(list(env.env.render()), axis=1)
agent = ev.make_agent('goal', 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt', 'checkpoints/jepa/smwm-c3/model.pt',
                      {"candidates": 32, "generate": 16, "execute": 1, "tau": 0.5, "timeout": 64})
goals = np.load('dataset/goals/scripted-val300-every80/goals.npz')
i = goals['seeds'].tolist().index(seed)
ref = goals['init_frames'][i]  # fixed pixels from file: isolates the encoder from rendering
z_ref = [agent._encode(ref[None])[0].cpu().numpy() for _ in range(3)]
z_live = agent._encode(frame[None])[0].cpu().numpy()
g = torch.Generator('cuda').manual_seed(seed)
h = torch.stack([(agent._encode(ref[None])[0]-agent.z_mean)/agent.z_std]*agent.policy.cfg.context)[None].expand(32, -1, -1)
blocks = agent.policy.sample(h, 16, agent.n_steps, agent.lag, g).float().cpu().numpy()
noise = torch.randn(1000, generator=torch.Generator('cuda').manual_seed(seed), device='cuda').cpu().numpy()
print('same process: render twice identical', np.array_equal(frame, frame2),
      '| encode same pixels 3x identical', all(np.array_equal(z_ref[0], z) for z in z_ref[1:]))
np.savez(sys.argv[1], frame=frame, z_ref=z_ref[0], z_live=z_live, blocks=blocks, noise=noise)
