"""Reference for the grasp diagnostic: run the scripted controller (the one that made the
subgoals) on the same scenes and log the same per-block box state, so planner tilt can be
compared with scripted tilt. Writes OUT/ep_<scene>_scripted.npz in diag_grasp.py's format
(no latent / goal_index).

usage: python scripts_wmp/diag_scripted.py --scenes 100 --gpus 0 --workers 8 --out DIR
"""
import argparse, json, multiprocessing as mp, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LIFT_FRAMES = 6


def init_worker(counter, gpus):
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpus[rank % len(gpus)])


def tilt_deg(xmat):
    return float(np.degrees(np.arccos(np.clip(abs(xmat.reshape(3, 3)[2, 2]), 0, 1))))


def run(job):
    seed, horizon, out = job
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    env.env.resolution = 128
    e = env.env
    policy = ScriptedStackPolicy(e, 'nominal', seed, recovery=True)
    n = len(e.object_ids)
    rest_z = np.array([e.data.xpos[b][2] for b in e.object_ids])
    log = {k: [] for k in ('step', 'placed', 'count', 'wrist', 'tilt_deg', 'pos', 'hand', 'table', 'ftrue', 'wtgt')}
    lifted_run = np.zeros(n, int)
    lift_frames, lift_meta = [], []
    info, t0 = {'placed': 0, 'count': 0}, time.time()
    for step in range(horizon):
        if step % 5 == 0:
            row = e.history[-1]
            tilts = [tilt_deg(e.data.xmat[b]) for b in e.object_ids]
            pos = np.array([e.data.xpos[b] for b in e.object_ids])
            hand, table = row['object_hand_contacts'].copy(), row['object_table_contacts'].copy()
            for i in range(n):
                held = hand[i] > 0 and table[i] == 0 and pos[i, 2]-rest_z[i] > .02
                lifted_run[i] = lifted_run[i]+1 if held else (lifted_run[i] if hand[i] > 0 else 0)
                if held and lifted_run[i] <= LIFT_FRAMES:
                    lift_frames.append(np.concatenate(list(e.render()), axis=1))
                    lift_meta.append([step//5, i, lifted_run[i], tilts[i]])
            log['step'].append(step); log['placed'].append(info['placed']); log['count'].append(info['count'])
            log['wrist'].append(e.data.qpos[e.qids[:3]].copy())
            log['tilt_deg'].append(tilts); log['pos'].append(pos); log['hand'].append(hand); log['table'].append(table)
            log['ftrue'].append(e.targets[3:].copy()); log['wtgt'].append(e.targets[:3].copy())
        action, _ = policy.action(e, e.elapsed_steps)
        if action is None:
            break
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    spec = e.config.objects
    np.savez_compressed(
        Path(out)/f'ep_{seed}_scripted.npz', **{k: np.asarray(v) for k, v in log.items()},
        rest_z=rest_z, size=np.array([s.size for s in spec]), material=np.array([s.material for s in spec]),
        lift_frames=np.asarray(lift_frames, np.uint8).reshape(-1, 128, 256, 3),
        lift_meta=np.asarray(lift_meta, np.float32).reshape(-1, 4),
        final_placed=info['placed'], final_count=info['count'])
    env.close()
    return dict(scene=seed, placed=int(info['placed']), seconds=round(time.time()-t0, 1), lifts=len(lift_meta))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--scenes', type=int, default=100)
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
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), [int(g) for g in a.gpus.split(',')])) as pool:
        for r in pool.map(run, [(sd, a.horizon, a.out) for sd in seeds]):
            print(json.dumps(r), flush=True)
    print('DIAG_DONE', flush=True)


if __name__ == '__main__':
    main()
