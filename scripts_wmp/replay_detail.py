"""Physical detail for a few recorded decisions: execute every candidate chunk, then hold still for 40 control steps,
and report where the carried box ends up relative to the top of the tower. Also saves the subgoal image next to
the chosen candidate's closest frame.
  python scripts_wmp/replay_detail.py results/replay/s100098_0 440 460 [--control 210 245]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_probe as rp  # noqa: E402


def centre(row, j):
    b = row['object_bounds'][j]
    return (b[0] + b[1]) / 2, b


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('steps', type=int, nargs='+')
    args = p.parse_args()
    rp.gpu_env()
    import torch
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import row_hand_parts, structure, tower
    from assignment.training.training.jepa import amp_dtype, load_model
    from PIL import Image
    meta, goal, decisions = pickle.loads((args.run / 'record.pkl').read_bytes())
    by_step = {d['step']: d for d in decisions}
    env = rp.make_env(meta['scene'])
    sim = env.env
    enc = load_model(rp.WM, 'cuda')[0].eval()
    with np.load(rp.GOALS) as f:
        row_i = f['seeds'].tolist().index(meta['scene'])
        sub = f['sub_frames'][row_i, :f['sub_count'][row_i]]
    out = []
    for st in args.steps:
        d = by_step[st]
        rp.restore(sim, d['snap'])
        row0 = sim.privileged()  # history is not part of the snapshot
        members, _ = structure(row0, env.goal, env.half)
        held = np.flatnonzero((row_hand_parts(row0)[0] >= 2) & ~members)
        tmem = tower(row0, env.goal, env.half)[0]
        top = int(np.flatnonzero(tmem)[np.argmax(row0['object_bounds'][tmem, 1, 2])]) if tmem.any() else None
        blocks = d['blocks']
        k, h = blocks.shape[:2]
        raw = np.clip(blocks * goal['a_std'] + goal['a_mean'], -1, 1).reshape(k, h, STRIDE, -1)
        res = []
        for c in range(k):
            rp.restore(sim, d['snap'])
            release_off, frames = None, []
            try:
                for b in range(h):
                    for a in raw[c, b]:
                        sim.step(a)
                        r = sim.history[-1]
                        if held.size and release_off is None and r['object_hand_contacts'][held[0]] == 0 and top is not None:
                            release_off = float(np.linalg.norm(centre(r, held[0])[0][:2] - centre(r, top)[0][:2]))
                    if c == d['best']:
                        frames.append(np.concatenate(list(sim.render()), axis=1))
                for _ in range(40):  # hold still and let the box settle
                    sim.step(np.zeros(raw.shape[-1], np.float32))
            except RuntimeError:
                res.append(dict(ok=False))
                continue
            r = sim.history[-1]
            placed = int(tower(r, env.goal, env.half)[0].sum())
            info = dict(ok=True, placed_after_settle=placed, release_offset_cm=None if release_off is None else round(100 * release_off, 2))
            if held.size and top is not None:
                cb, bb = centre(r, held[0])
                info['final_offset_cm'] = round(100 * float(np.linalg.norm(cb[:2] - centre(r, top)[0][:2])), 2)
                info['final_height_cm'] = round(100 * float(bb[0, 2]), 2)
            res.append(info)
            if c == d['best']:
                x = torch.from_numpy(np.stack(frames)).cuda()[:, None]
                with torch.no_grad(), torch.autocast('cuda', amp_dtype()):
                    z = enc.encode(x)[:, 0].float().cpu().numpy()
                g = goal['goals'][d['index']]
                j = int(((z - g) ** 2).sum(-1).argmin())
                img = np.concatenate([sub[d['index']], frames[j], frames[-1]], axis=0)
                Image.fromarray(img).save(args.run / f'pick_{st}.png')
        ok = [r for r in res if r['ok']]
        summ = dict(step=st, index=d['index'], held_box=held.tolist(), tower_top=top, k=len(ok),
                    placed_after_settle=[r['placed_after_settle'] for r in ok],
                    pick=res[d['best']],
                    release_offset_cm_median=float(np.median([r['release_offset_cm'] for r in ok if r.get('release_offset_cm') is not None] or [np.nan])),
                    n_released=sum(r.get('release_offset_cm') is not None for r in ok),
                    final_height_cm=[r.get('final_height_cm') for r in ok][:8])
        print(json.dumps(summ), flush=True)
        out.append(dict(summary=summ, candidates=res))
    (args.run / 'detail.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
