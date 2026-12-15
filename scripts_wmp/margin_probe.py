"""How decisive is the planner's candidate choice, and how much does render-level pixel noise move it?

Runs full episodes with the best config. At every replan, with the SAME candidate chunks:
  - d: squared latent distance of each candidate's predicted end latent to the active subgoal
  - margin = (d_2nd - d_best) / d_best
  - re-score after perturbing the current frame like the MSAA noise (5 random pixels, one channel +-1)
    -> relative score shift, and whether the argmin flips
  - also re-score with a different policy noise draw is NOT done (candidates fixed on purpose)
And after executing, the world model's 1-block prediction error for the executed block vs. the real next latent.
usage: python margin_probe.py SCENES OUT.npz
"""
import sys
import numpy as np
import torch
from assignment.training.planning import evaluate as ev
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig

N_SCENES, OUT = int(sys.argv[1]), sys.argv[2]
CFG = {"candidates": 32, "generate": 16, "execute": 1, "tau": 0.5, "timeout": 64}
agent = ev.make_agent('goal', 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt', 'checkpoints/jepa/smwm-c3/model.pt', CFG)
goals_path = 'dataset/goals/scripted-val300-every80/goals.npz'
seeds = np.load(goals_path)['seeds'][:N_SCENES].tolist()

cache = {}
orig_sample = agent.policy.sample


def sample_and_keep(*a, **k):
    out = orig_sample(*a, **k)
    cache['blocks'] = out
    return out


agent.policy.sample = sample_and_keep
rng = np.random.default_rng(0)
rows = []


@torch.no_grad()
def score(frames_lat, past, blocks, goal):
    n = len(blocks)
    acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
    with agent._autocast():
        pred = agent.encoder.rollout(torch.stack(frames_lat)[None].expand(n, -1, -1),
                                     agent.encoder.action_encoder(acts), agent.generate)
    return pred.float(), (pred[:, -1].float()-goal).square().sum(-1)


for seed in seeds:
    goal_frames, init_frame = ev.scene_goal_frames(goals_path, seed)
    agent.reset(goal_frames, init_frame, seed)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    e = env.env
    prev_pred1 = None
    for step in range(1795):
        if step % STRIDE == 0:
            frame = np.concatenate(list(e.render()), axis=1)
            z_now = agent._encode(frame[None])[0]
            if prev_pred1 is not None:  # 1-block model error for the block just executed
                rows[-1]['wm_err1'] = float((prev_pred1-z_now).norm())
                rows[-1]['move1'] = float((rows[-1]['_z']-z_now).norm())
            executed_before = list(agent.executed)
            block = agent.step(frame)
            blocks = cache['blocks']
            F = agent.frames
            past = executed_before[len(executed_before)-len(F)+1:] if len(F) > 1 else []
            goal = agent.goals[agent.index]
            pred, d = score(F, past, blocks, goal)
            # perturb: 5 random pixels, one channel, +-1 (the size of the MSAA noise)
            fp = frame.copy()
            ys, xs, cs = rng.integers(0, 128, 5), rng.integers(0, 256, 5), rng.integers(0, 3, 5)
            fp[ys, xs, cs] = np.clip(fp[ys, xs, cs].astype(int)+rng.choice([-1, 1], 5), 0, 255)
            zp = agent._encode(fp[None])[0]
            _, dp = score(F[:-1]+[zp], past, blocks, goal)
            ds = d.sort().values
            best = int(d.argmin())
            rows.append(dict(scene=seed, block=step//STRIDE, index=agent.index,
                             d1=float(ds[0]), d2=float(ds[1]), dmed=float(ds.median()), gap=float(agent.gap[agent.index]),
                             margin=float((ds[1]-ds[0])/ds[0]), shift=float(((dp-d).abs()/ds[0]).max()),
                             flip=int(dp.argmin()) != best, zpert=float((zp-z_now).norm()/z_now.norm()),
                             _z=z_now, wm_err1=np.nan, move1=np.nan))
            prev_pred1 = pred[best, 0]
        _, _, term, trunc, info = env.step(block[step % STRIDE])
        if term or trunc:
            break
    env.close()
    print(f'scene {seed}: max placed {info["placed"]}, replans {sum(r["scene"] == seed for r in rows)}', flush=True)

keys = [k for k in rows[0] if not k.startswith('_')]
np.savez(OUT, **{k: np.array([r[k] for r in rows]) for k in keys})
R = {k: np.array([r[k] for r in rows], float) for k in keys}
print(f"replans {len(rows)}")
print(f"relative latent change from 5 pixels +-1: median {np.median(R['zpert'])*100:.2f}% of |z|")
print(f"best-vs-2nd margin (d2-d1)/d1: p10 {np.percentile(R['margin'], 10)*100:.2f}%  median {np.median(R['margin'])*100:.2f}%  p90 {np.percentile(R['margin'], 90)*100:.2f}%")
print(f"score shift from pixel noise (max over candidates, rel. to d1): median {np.median(R['shift'])*100:.2f}%  p90 {np.percentile(R['shift'], 90)*100:.2f}%")
print(f"argmin flips under pixel noise: {np.mean(R['flip'])*100:.1f}% of replans")
print(f"spread of candidate scores: median (d_median-d_best)/d_best {np.median((R['dmed']-R['d1'])/R['d1'])*100:.1f}%")
ok = ~np.isnan(R['wm_err1'])
print(f"world-model 1-block prediction error / actual 1-block latent motion: median {np.median(R['wm_err1'][ok]/R['move1'][ok]):.2f}")
print(f"world-model 1-block error vs pixel-noise latent change: {np.median(R['wm_err1'][ok])/np.median(R['zpert']*np.array([float(r['_z'].norm()) for r in rows])):.0f}x larger")
