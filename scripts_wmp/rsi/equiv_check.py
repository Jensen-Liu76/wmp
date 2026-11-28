"""Check a new agent.py against an old frozen copy: drive one episode with the OLD agent, record frames,
replay the same frames into the NEW agent (same seed), and require identical actions.
usage: python equiv_check.py OLD_SRC_DIR CONFIG_JSON [BLOCKS] [NEW_ONLY_JSON]
NEW_ONLY_JSON: extra kwargs given to the new agent only (e.g. '{"graphs":true}')."""
import importlib.util, json, sys
import numpy as np
from assignment.training.planning import evaluate as ev
from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
import assignment.training.planning.agent as new_mod

old_dir, cfg = sys.argv[1], json.loads(sys.argv[2])
n_blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 120
new_only = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
spec = importlib.util.spec_from_file_location('old_agent', f'{old_dir}/assignment/training/planning/agent.py')
old_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(old_mod)
P, W = 'checkpoints/policy/df-smwm-c1-sigma04/policy.pt', 'checkpoints/jepa/smwm-c3/model.pt'
kw = dict(cfg); gen = kw.pop('generate'); exe = kw.pop('execute')
agents = [old_mod.GoalPlanningAgent(P, 'cuda', generate=gen, execute=exe, world_model=W, **kw),
          new_mod.GoalPlanningAgent(P, 'cuda', generate=gen, execute=exe, world_model=W, **kw, **new_only)]
goals = 'dataset/goals/scripted-val300-every80/goals.npz'
seed = 100035
gf, init = ev.scene_goal_frames(goals, seed)
for a in agents:
    a.reset(gf, init, seed)
env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
env.reset(('init', seed)); env.env.resolution = 128
mism = 0
for step in range(n_blocks*STRIDE):
    if step % STRIDE == 0:
        frame = np.concatenate(list(env.env.render()), axis=1)
        b_old, b_new = agents[0].step(frame), agents[1].step(frame)
        mism += not np.array_equal(b_old, b_new)
    env.step(b_old[step % STRIDE])
print(f'config {cfg} new-only {new_only}: {n_blocks} blocks, mismatching actions {mism}, '
      f'kept old/new {agents[0].kept}/{agents[1].kept}')
