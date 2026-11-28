"""Planner time per replan with and without CUDA graphs on identical frames.
usage: python graph_speed.py CONFIG_JSON [BLOCKS]
Drives one episode with an eager agent to record frames, then replays those frames into a fresh eager
agent and a fresh graphs agent (twice each; the first graphs pass includes capture) and times step()."""
import json, sys, time
import numpy as np
import torch
from assignment.training.planning import evaluate as ev
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.agent import GoalPlanningAgent

cfg = json.loads(sys.argv[1])
n_blocks = int(sys.argv[2]) if len(sys.argv) > 2 else 80
P, W = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt', 'checkpoints/jepa/smwm-c3/model.pt'
kw = dict(cfg); gen = kw.pop('generate'); exe = kw.pop('execute')
goals, seed = 'dataset/goals/scripted-val300-every80/goals.npz', 100035
gf, init = ev.scene_goal_frames(goals, seed)

rec = GoalPlanningAgent(P, 'cuda', generate=gen, execute=exe, world_model=W, **kw)
rec.reset(gf, init, seed)
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
env.reset(('init', seed)); env.env.resolution = 128
frames, actions = [], []
for step in range(n_blocks*STRIDE):
    if step % STRIDE == 0:
        frames.append(np.concatenate(list(env.env.render()), axis=1))
        b = rec.step(frames[-1]); actions.append(b)
    env.step(b[step % STRIDE])

for graphs in (False, True):
    agent = GoalPlanningAgent(P, 'cuda', generate=gen, execute=exe, world_model=W, graphs=graphs, **kw)
    for rep in range(2):
        agent.reset(gf, init, seed)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        same = 0
        for f, a in zip(frames, actions):
            same += np.array_equal(agent.step(f), a)
        torch.cuda.synchronize(); dt = time.perf_counter()-t0
        print(f'graphs={graphs} pass {rep}: {1000*dt/len(frames):.1f} ms/replan over {len(frames)} blocks, '
              f'actions equal to recording {same}/{len(frames)}', flush=True)
print('SPEED_DONE')
