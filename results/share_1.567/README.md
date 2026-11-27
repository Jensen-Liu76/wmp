# Planner that reaches 1.567 mean boxes

Config: `GoalPlanningAgent` with
`{"candidates": 32, "generate": 16, "execute": 1, "tau": 0.5, "timeout": 64}`
(32 candidates, subgoal switch threshold tau 0.5, force the next subgoal after 64 replans
= 32 s without progress). Result on 300 val scenes x sample seeds 0/2/3: 1.567 mean boxes
(baseline README config on the same episodes: 1.364).

## Files
- `agent.py` (snapshot of commit 6cf2165; the live file on this branch may have newer, off-by-default options): drop-in replacement for `assignment/training/planning/agent.py`.
  Only changes vs the course repo: the `timeout` option (plus `lookahead`/`agg`, which are
  off by default and were not used here). With defaults it behaves exactly like the original.
- `agent_vs_course_repo.diff`: the same change as a diff against the course repo.
- `episodes_c32_tau0.5_timeout64.csv`: all 900 episodes (300 scenes x 3 sample seeds).

## Reproduce
```bash
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs '{"candidates":32,"generate":16,"execute":1,"tau":0.5,"timeout":64}'
```
Episodes are deterministic per (scene_seed, sample_seed).

## CSV columns
- `scene_seed`, `sample_seed`: the episode (episode RNG seed = scene_seed + 1e6 * sample_seed)
- `max_placed`: the most boxes on the tower at any time (the metric)
- `first_placement_step`: control step at which box 1 was counted as placed (empty if never)
- `placement_steps`: steps at which the tower first reached 1, 2, ... boxes
- `final_count`: boxes on the tower at episode end (lower than max_placed = boxes fell off)
- `goal_index` / `num_subgoals`: subgoal reached by the end / number of subgoals in the scene
- `timeout_skips`: times the 64-replan timeout forced the next subgoal
- `ground_falls`, `grasp_steps`, `lifted_steps`, `episode_steps`, `success`, `planner_seconds`:
  as in evaluate.py's per-episode JSON (1 control step = 0.1 s; horizon 1795)
