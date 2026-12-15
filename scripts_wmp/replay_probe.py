"""Replay probe: is a stall a ranking failure or a proposal failure?

record  Run one episode (scene, sample seed, planner config) like evaluate.run_episode. At every decision save the
        simulator snapshot, the K candidate chunks, the world model's predicted latents and scores, and the pick.
replay  For selected decisions, restore the snapshot and execute every candidate's full 16-block chunk open-loop
        (the horizon the world model scored), render and encode each block, and record what physically happened.
analyse Score each candidate with the planner's own rule on the TRUE latents and compare with the world model's pick.

  python scripts_wmp/replay_probe.py --scene 100098 --sample-seed 0 --out results/replay/s100098_0 --workers 8
"""
import argparse
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np

POLICY = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt'
WM = 'checkpoints/jepa/smwm-c3/model.pt'
GOALS = 'dataset/goals/scripted-val300-every80/goals.npz'


def gpu_env():
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = os.environ.get('PROBE_EGL', '0')   # athena: EGL 0 = CUDA 1
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('PROBE_CUDA', '1')


def save(sim):
    import mujoco
    from assignment.training.data.recording import STATE_SPEC
    state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC), np.float64)
    mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
    return dict(state=state, targets=sim.targets.copy(), elapsed=sim.elapsed_steps, status=sim.status,
                stop=sim.stop_reason, fin=sim.finalization_steps, hlen=len(sim.history))


def restore(sim, snap):
    import mujoco
    from assignment.training.data.recording import STATE_SPEC
    mujoco.mj_setState(sim.model, sim.data, snap['state'], STATE_SPEC)
    mujoco.mj_forward(sim.model, sim.data)
    sim.targets = snap['targets'].copy()
    sim.data.ctrl[:] = sim.targets
    sim.elapsed_steps = snap['elapsed']
    sim.status, sim.stop_reason = snap['status'], snap['stop']
    sim.finalization_steps = snap['fin']
    while len(sim.history) > snap['hlen']:
        sim.history.pop()
    sim.data.warning.number[:] = 0


def phys(row, goal, half):
    """placed count, grasping a loose box, lifting a loose box."""
    from assignment.training.data.signals import row_hand_parts, row_lifted, structure, tower
    members = structure(row, goal, half)[0]
    placed = int(tower(row, goal, half)[0].sum())
    grasp = bool(((row_hand_parts(row)[0] >= 2) & ~members).any())
    lifted = bool((row_lifted(row) & ~members).any())
    return placed, grasp, lifted


def make_env(scene):
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), scene)
    env.reset(('init', scene))
    env.env.resolution = 128
    return env


def record(args, config):
    gpu_env()
    import torch
    from assignment.training.data.cache import STRIDE
    from assignment.training.planning.evaluate import make_agent, scene_goal_frames
    agent = make_agent('goal', POLICY, WM, config)
    goal_frames, init_frame = scene_goal_frames(GOALS, args.scene)
    agent.reset(goal_frames, init_frame, args.scene + 1_000_000 * args.sample_seed)
    cur = {}
    o_sample, o_roll = agent._sample, agent._rollout
    agent._sample = lambda z: cur.__setitem__('blocks', o_sample(z).detach().float().clone()) or cur['blocks']
    agent._rollout = lambda b: cur.__setitem__('pred', o_roll(b).detach().float().clone()) or cur['pred']
    env = make_env(args.scene)
    sim = env.env
    decisions, max_placed, stage_steps, info = [], 0, [], {}
    for step in range(1795):
        if step % STRIDE == 0:
            snap = save(sim)
            frame = np.concatenate(list(sim.render()), axis=1)
            cur.clear()
            block = agent.step(frame)
            scores = agent.last_distance.float().cpu().numpy()
            best = int(scores.argmin())
            exp = np.clip(cur['blocks'][best, 0].cpu().numpy() * agent.a_std + agent.a_mean, -1, 1).reshape(STRIDE, -1)
            assert np.allclose(exp, block, atol=1e-5), 'executed block is not the argmin candidate'
            placed, grasp, lifted = phys(sim.history[-1], env.goal, env.half)
            decisions.append(dict(step=step, index=int(agent.index), skips=int(agent.skips), snap=snap, best=best,
                                  scores=scores, blocks=cur['blocks'].cpu().numpy().astype(np.float32),
                                  pred=cur['pred'].cpu().numpy().astype(np.float16), placed=placed, grasp=grasp,
                                  lifted=lifted))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step + 1)
        max_placed = max(max_placed, info['placed'])
        if terminated or truncated:
            break
    env.close()
    meta = dict(scene=args.scene, sample_seed=args.sample_seed, config=config, steps=step + 1, max_placed=max_placed,
                final_count=int(info.get('count', 0)), stage_steps=stage_steps, goals=len(goal_frames),
                final_index=int(agent.index), skips=int(agent.skips))
    goal = dict(goals=agent.goals.float().cpu().numpy(), gap=agent.gap.float().cpu().numpy(),
                norm=agent.norm.float().cpu().numpy(), tau=float(agent.tau),
                a_mean=agent.a_mean, a_std=agent.a_std)
    return meta, goal, decisions


_w = {}


def init_replay():
    gpu_env()
    import torch
    torch.set_num_threads(2)


def replay_one(job):
    scene, d, a_mean, a_std = job
    import torch
    from assignment.training.data.cache import STRIDE
    from assignment.training.training.jepa import amp_dtype, load_model
    if 'enc' not in _w:
        _w['enc'] = load_model(WM, 'cuda')[0].eval()
        _w['dtype'] = amp_dtype()
    if _w.get('scene') != scene:
        if 'env' in _w:
            _w['env'].close()
        _w['env'], _w['scene'] = make_env(scene), scene
    env = _w['env']
    sim = env.env
    blocks = d['blocks']
    k, h = blocks.shape[:2]
    raw = np.clip(blocks * a_std + a_mean, -1, 1).reshape(k, h, STRIDE, -1)
    shots = np.zeros((k, h, 128, 256, 3), np.uint8)
    restore(sim, d['snap'])
    now = np.concatenate(list(sim.render()), axis=1)
    out = dict(ok=np.ones(k, bool), placed_max=np.zeros(k, int), placed_end=np.zeros(k, int),
               grasp_end=np.zeros(k, bool), lifted_end=np.zeros(k, bool), ground=np.zeros(k, int))
    for c in range(k):
        restore(sim, d['snap'])
        try:
            for b in range(h):
                for a in raw[c, b]:
                    sim.step(a)
                    row = sim.history[-1]
                    out['ground'][c] += int((row['object_ground_contacts'] > 0).any())
                shots[c, b] = np.concatenate(list(sim.render()), axis=1)
                out['placed_max'][c] = max(out['placed_max'][c], phys(sim.history[-1], env.goal, env.half)[0])
        except RuntimeError:
            out['ok'][c] = False
            continue
        out['placed_end'][c], out['grasp_end'][c], out['lifted_end'][c] = phys(sim.history[-1], env.goal, env.half)
    x = torch.from_numpy(np.concatenate([now[None], shots.reshape(-1, 128, 256, 3)])).cuda()[:, None]
    zs = []
    with torch.no_grad(), torch.autocast('cuda', _w['dtype']):
        for i in range(0, len(x), 128):
            zs.append(_w['enc'].encode(x[i:i + 128])[:, 0].float())
    zs = torch.cat(zs)
    out['z0'] = zs[0].cpu().numpy().astype(np.float32)
    out['true'] = zs[1:].view(k, h, -1).cpu().numpy().astype(np.float32)
    out['step'] = d['step']
    return out


def select(meta, decisions, timeout, n_stall=8, n_ctrl=8):
    """Stall: the first run of >= timeout/2 decisions on one subgoal after the last placement (else after
    the first decision). Control: decisions spread over the run-up to the first placement."""
    idx = np.array([d['index'] for d in decisions])
    steps = np.array([d['step'] for d in decisions])
    after = meta['stage_steps'][-1] if meta['stage_steps'] else 0
    runs, s = [], 0
    for i in range(1, len(idx) + 1):
        if i == len(idx) or idx[i] != idx[s]:
            runs.append((s, i))
            s = i
    stall = next(((a, b) for a, b in runs if steps[a] >= after and b - a >= timeout // 2), None)
    if stall is None:
        stall = max(runs, key=lambda r: r[1] - r[0])
    a, b = stall
    pick = list(range(a, min(b, a + 4 * n_stall), 4))[:n_stall]
    first = meta['stage_steps'][0] if meta['stage_steps'] else steps[-1]
    ctrl_pool = [i for i in range(3, len(decisions)) if steps[i] < first]
    ctrl = [ctrl_pool[j] for j in np.linspace(0, len(ctrl_pool) - 1, n_ctrl).round().astype(int)] if ctrl_pool else []
    return dict(stall=(int(a), int(b)), stall_index=int(idx[a]), stall_decisions=pick, control_decisions=ctrl)


def analyse(goal, d, r):
    g, gap, norm, tau = goal['goals'][d['index']], goal['gap'][d['index']], goal['norm'][d['index']], goal['tau']
    dist_true = ((r['true'] - g) ** 2).sum(-1)                    # (K, 16)
    dist_pred = ((d['pred'].astype(np.float32) - g) ** 2).sum(-1)
    true_score = (1 - dist_true / norm).max(1)
    pred_score = -d['scores']
    ok = r['ok']
    true_score = np.where(ok, true_score, -np.inf)
    reach_true = (dist_true < tau * gap).any(1) & ok
    reach_pred = (dist_pred < tau * gap).any(1)
    best, tbest = d['best'], int(true_score.argmax())
    thr = tau * gap
    first = np.where((dist_true < thr).any(1), (dist_true < thr).argmax(1) + 1, 99)  # blocks until the subgoal
    first = np.where(ok, first, 99)
    order = np.argsort(-true_score)
    rank = int(np.where(order == best)[0][0]) + 1
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)  # noqa: E731
    rho = float(np.corrcoef(rk(pred_score[ok]), rk(true_score[ok]))[0, 1]) if ok.sum() > 2 else float('nan')
    placed0 = d['placed']
    better_phys = (r['placed_max'] > placed0) & ok
    if reach_true[best]:
        verdict = 'pick reaches subgoal'
    elif reach_true.any():
        verdict = 'ranking (an alternative reaches, the pick does not)'
    else:
        verdict = 'proposal (no candidate reaches)'
    return dict(step=d['step'], index=d['index'], placed=placed0, grasp=d['grasp'], lifted=d['lifted'],
                k=int(ok.sum()), pick_true=round(float(true_score[best]), 3), best_true=round(float(true_score[tbest]), 3),
                regret=round(float(true_score[tbest] - true_score[best]), 3), pick_rank_true=rank,
                wm_rank_of_true_best=int(np.where(np.argsort(d['scores']) == tbest)[0][0]) + 1, spearman=round(rho, 3),
                n_reach_true=int(reach_true.sum()), n_reach_pred=int(reach_pred.sum()), pick_reach_true=bool(reach_true[best]),
                pick_reach_pred=bool(reach_pred[best]), n_place_more=int(better_phys.sum()),
                pick_place_more=bool(better_phys[best]), n_lift_end=int((r['lifted_end'] & ok).sum()),
                n_grasp_end=int((r['grasp_end'] & ok).sum()), n_ground=int(((r['ground'] > 0) & ok).sum()),
                now_over_thr=round(float(((r['z0'] - g) ** 2).sum() / thr), 3),
                pick_min_over_thr=round(float(dist_true[best].min() / thr), 3), pick_blocks_to_goal=int(first[best]),
                fastest_blocks_to_goal=int(first.min()), median_blocks_to_goal=float(np.median(first)),
                pick_placed_end=int(r['placed_end'][best]), verdict=verdict)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scene', type=int, required=True)
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--config', default='{"candidates":32,"generate":16,"execute":1,"graphs":true,"tau":0.5,"timeout":64,"temp":0.5,"agg":"max"}')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--n-stall', type=int, default=8)
    p.add_argument('--n-ctrl', type=int, default=8)
    args = p.parse_args()
    config = json.loads(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    rec = args.out / 'record.pkl'
    t0 = time.time()
    if rec.exists():
        meta, goal, decisions = pickle.loads(rec.read_bytes())
    else:
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(1, mp_context=ctx) as pool:   # own process: EGL/CUDA env set before imports
            meta, goal, decisions = pool.submit(record, args, config).result()
        rec.write_bytes(pickle.dumps((meta, goal, decisions)))
    print(json.dumps(dict(meta, record_s=round(time.time() - t0, 1))), flush=True)
    sel = select(meta, decisions, config.get('timeout', 64), args.n_stall, args.n_ctrl)
    print(json.dumps(dict(sel, stall_steps=[decisions[sel['stall'][0]]['step'], decisions[sel['stall'][1] - 1]['step']])), flush=True)
    todo = [('stall', i) for i in sel['stall_decisions']] + [('control', i) for i in sel['control_decisions']]
    jobs = [(args.scene, decisions[i], goal['a_mean'], goal['a_std']) for _, i in todo]
    t1 = time.time()
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_replay) as pool:
        replays = list(pool.map(replay_one, jobs))
    rows = []
    for (kind, i), r in zip(todo, replays):
        row = dict(kind=kind, **analyse(goal, decisions[i], r))
        rows.append(row)
        print(json.dumps(row), flush=True)
    (args.out / 'replay.json').write_text(json.dumps(dict(meta=meta, selection=sel, rows=rows,
                                                         replay_s=round(time.time() - t1, 1)), indent=1))
    print('DONE', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
