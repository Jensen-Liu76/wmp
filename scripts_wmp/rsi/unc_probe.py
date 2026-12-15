"""Scale probe for unc_w: at each replan of one BEST0 episode, compare the spread across candidates of
d = ||z_hat - g||^2 with u = ||z_hat - z_hat_ctx1||^2. usage: python unc_probe.py [BLOCKS]"""
import sys
import numpy as np
import torch
from assignment.training.planning import evaluate as ev
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig

CFG = {"candidates": 32, "generate": 16, "execute": 1, "tau": 0.5, "timeout": 64}
agent = ev.make_agent('goal', 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt', 'checkpoints/jepa/smwm-c3/model.pt', CFG)
cache = {}
orig = agent.policy.sample


def keep(*a, **k):
    cache['b'] = orig(*a, **k)
    return cache['b']


agent.policy.sample = keep
goals = 'dataset/goals/scripted-val300-every80/goals.npz'
seed = 100035
gf, init = ev.scene_goal_frames(goals, seed)
agent.reset(gf, init, seed)
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
env.reset(('init', seed)); env.env.resolution = 128
rows = []
BLOCKS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
for step in range(BLOCKS*STRIDE):
    if step % STRIDE == 0:
        frame = np.concatenate(list(env.env.render()), axis=1)
        block = agent.step(frame)
        if len(agent.frames) > 1:
            b, n = cache['b'], len(cache['b'])
            with torch.no_grad(), agent._autocast():
                past = agent.executed[len(agent.executed)-1-len(agent.frames)+1:-1]
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), b], 1)
                p3 = agent.encoder.rollout(torch.stack(agent.frames)[None].expand(n, -1, -1), agent.encoder.action_encoder(acts), agent.generate)[:, -1].float()
                p1 = agent.encoder.rollout(agent.frames[-1][None, None].expand(n, -1, -1), agent.encoder.action_encoder(b), agent.generate)[:, -1].float()
            d = (p3-agent.goals[agent.index]).square().sum(-1)
            u = (p3-p1).square().sum(-1)
            rows.append((float(d.std()), float(u.std()), float(d.median()), float(u.median()),
                         float(torch.corrcoef(torch.stack([d, u]))[0, 1])))
    env.step(block[step % STRIDE])
r = np.array(rows)
print(f'replans {len(r)}: median std(d) {np.median(r[:,0]):.3g}  std(u) {np.median(r[:,1]):.3g}  '
      f'median d {np.median(r[:,2]):.3g}  median u {np.median(r[:,3]):.3g}  corr(d,u) {np.nanmedian(r[:,4]):.2f}')
print(f'unc_w that makes the u-spread equal to the d-spread: {np.median(r[:,0]/r[:,1]):.3g}')
