"""Grasp diagnostic: re-run planner episodes and log, every block (STRIDE control steps),
privileged box state (analysis only; never fed to the agent) plus the agent's frame latent.

Per episode writes OUT/ep_<scene>_s<sample>.npz with
  step (T,), placed (T,), count (T,), goal_index (T,), wrist (T,3), latent (T,192) f16,
  tilt_deg (T,N) box tilt from upright, pos (T,N,3), hand (T,N) hand-contact count,
  table (T,N) table-contact count, rest_z (N,), size (N,3), material (N,) str,
  lift_frames (K,128,256,3) u8 + lift_meta (K,4) [block, object, k-th lifted block, tilt]
lift_frames are the first LIFT_FRAMES blocks of every hold in which the box is >2cm above rest.

usage: python scripts_wmp/diag_grasp.py --config JSON --scenes 100 --sample-seed 0 --gpus 0 --workers 8 --out DIR
"""
import argparse, json, multiprocessing as mp, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from assignment.training.planning import evaluate as ev

LIFT_FRAMES = 6


def tilt_deg(xmat):
    return float(np.degrees(np.arccos(np.clip(abs(xmat.reshape(3, 3)[2, 2]), 0, 1))))


def run(job):
    checkpoint, world_model, config, seed, goals, sample_seed, horizon, out = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    agent = ev.make_agent('goal', checkpoint, world_model, config)
    goal_frames, init_frame = ev.scene_goal_frames(goals, seed)
    agent.reset(goal_frames, init_frame, seed+1_000_000*sample_seed)
    task = TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    e = env.env
    n = len(e.object_ids)
    rest_z = np.array([e.data.xpos[b][2] for b in e.object_ids])
    log = {k: [] for k in ('step', 'placed', 'count', 'goal_index', 'wrist', 'latent', 'tilt_deg', 'pos', 'hand', 'table', 'ftrue', 'fagent', 'wtgt')}
    lifted_run = np.zeros(n, int)
    lift_frames, lift_meta = [], []
    info, t0 = {'placed': 0, 'count': 0}, time.time()
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(e.render()), axis=1)
            block = agent.step(frame)
            row = e.history[-1]
            tilts = [tilt_deg(e.data.xmat[b]) for b in e.object_ids]
            pos = np.array([e.data.xpos[b] for b in e.object_ids])
            hand = row['object_hand_contacts'].copy()
            table = row['object_table_contacts'].copy()
            for i in range(n):
                held = hand[i] > 0 and table[i] == 0 and pos[i, 2]-rest_z[i] > .02
                lifted_run[i] = lifted_run[i]+1 if held else (lifted_run[i] if hand[i] > 0 else 0)
                if held and lifted_run[i] <= LIFT_FRAMES:
                    lift_frames.append(frame)
                    lift_meta.append([step//STRIDE, i, lifted_run[i], tilts[i]])
            log['step'].append(step); log['placed'].append(info['placed']); log['count'].append(info['count'])
            log['goal_index'].append(agent.index); log['wrist'].append(e.data.qpos[e.qids[:3]].copy())
            log['latent'].append(agent.frames[-1].cpu().numpy().astype(np.float16))
            log['tilt_deg'].append(tilts); log['pos'].append(pos); log['hand'].append(hand); log['table'].append(table)
            log['ftrue'].append(e.targets[3:].copy())  # analysis only
            log['wtgt'].append(e.targets[:3].copy())  # analysis only
            log['fagent'].append(agent.fingers.copy() if getattr(agent, 'fingers', None) is not None else np.zeros(22))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        if terminated or truncated:
            break
    spec = e.config.objects
    np.savez_compressed(
        Path(out)/f'ep_{seed}_s{sample_seed}.npz', **{k: np.asarray(v) for k, v in log.items()},
        rest_z=rest_z, size=np.array([s.size for s in spec]), material=np.array([s.material for s in spec]),
        lift_frames=np.asarray(lift_frames, np.uint8).reshape(-1, 128, 256, 3),
        lift_meta=np.asarray(lift_meta, np.float32).reshape(-1, 4),
        final_placed=info['placed'], final_count=info['count'],
        trace=np.asarray(getattr(agent, 'trace', []), np.float32).reshape(-1, 5), vetoed=getattr(agent, 'vetoed', 0))
    env.close()
    return dict(scene=seed, placed=int(info['placed']), vetoed=int(getattr(agent, 'vetoed', 0)), seconds=round(time.time()-t0, 1), lifts=len(lift_meta))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='checkpoints/policy/df-smwm-c1-sigma04/policy.pt')
    p.add_argument('--world-model', default='checkpoints/jepa/smwm-c3/model.pt')
    p.add_argument('--goals', default='dataset/goals/scripted-val300-every80/goals.npz')
    p.add_argument('--config', required=True)
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--scenes', type=int, default=100)
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    from assignment.training.data.signals import scene_split
    seeds, s = [], a.start_seed
    while len(seeds) < a.scenes:
        if scene_split(s) == 'val':
            seeds.append(s)
        s += 1
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out)/'config.json').write_text(json.dumps(vars(a), indent=1))
    ctx = mp.get_context('spawn')
    jobs = [(a.checkpoint, a.world_model, json.loads(a.config), sd, a.goals, a.sample_seed, a.horizon, a.out) for sd in seeds]
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=ev.init_worker,
                             initargs=(ctx.Value('i', 0), [int(g) for g in a.gpus.split(',')])) as pool:
        for r in pool.map(run, jobs):
            print(json.dumps(r), flush=True)
    print('DIAG_DONE', flush=True)


if __name__ == '__main__':
    main()
