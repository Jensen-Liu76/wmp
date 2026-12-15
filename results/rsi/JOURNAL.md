# Autonomous planner-improvement loop (athena)

Read this file first on every loop iteration. Append to "Log" after every decision. Keep it the single source of truth.

## Goal and stopping
- GOAL: mean max_placed >= 1.75 on the HOLDOUT split (val scenes 101-300, n200, sample seed 0), for a config that also passes the acceptance rule below.
- BUDGET: 12 wall-clock hours from START. START = 2026-11-28 04:53 EST. DEADLINE = 2026-11-28 16:53 EST.
- Stop when the goal is met, or the deadline passes, or nothing is left worth trying. Do not launch a job that cannot finish before DEADLINE. On stop: write the final report section below and end the loop.

## Fixed rules
- Change only the planner (`assignment/training/planning/agent.py`, and `evaluate.py` only for logging). World model, policy, subgoals (goals.npz), env loop and the metric stay frozen.
- athena only, GPU 1 only (RTX PRO 6000). Never use GPU 0 or Presto. `scripts_wmp/rsi/launch.sh` refuses if someone else is on GPU 1; if so, wait and retry later, do not take another GPU.
- At most 40 eval workers on GPU 1 at once (32+ in one job once crashed with BrokenProcessPool under memory pressure; 2 jobs x 20 is OK to try, watch `free -g`).
- New options must default to off so the old best config is unchanged when the option is absent.
- Each launch freezes a copy of the code (`results/rsi/NAME/src`), so editing agent.py while a job runs is safe.
- Git: commit on athena (`planning-dev`, author Jensen-Liu76 noreply, never the private email) when an option is implemented and smoke-tested, with message saying what it does. athena cannot push; at the end, the commits get pushed from Presto via a git bundle (ask the user before pushing).
- No messages to anyone, no changes to the upstream course repo, no other machines.

## Evaluation protocol
- SEARCH split: val scenes 1-100 (`launch.sh NAME search WORKERS CFG...`), ~21 min per config at 20 workers (best config, 32 candidates). Slower configs take longer: check `sec/ep`.
- HOLDOUT split: val scenes 101-300 (`launch.sh NAME holdout ...`), ~42 min per config. Use ONLY to confirm a search winner, never to pick among variants.
- Compare with `python scripts_wmp/rsi/compare.py REF.json NEW.json|DIR ...` (paired by scene, bootstrap CI on max_placed diff).
- athena GPU 1 rendering is non-deterministic (MSAA + translucent goal pad): the same config twice differs on ~70% of scenes; 100-scene paired CI half-width is about ±0.25. A +0.1 effect is invisible at n100. Consequences:
  - A search result counts as promising if diff >= +0.08 and P(diff>0) >= 0.75, or it is clearly the best of a monotone trend.
  - Promising -> run it on HOLDOUT. ACCEPT if holdout diff vs the current best's holdout run has P(diff>0) >= 0.9 and diff > 0. Then it becomes the new current best (for both splits).
  - Don't over-test the holdout: at most ~6 holdout runs in total.
- GPU 1 is ~86% busy with one 20-worker job, so a second parallel job mostly shares the GPU rather than doubling throughput.
- Prefer batching several configs in one launch (they run one after another, same worker pool).

## Reference runs
- Best config (BEST0): `{"candidates":32,"generate":16,"execute":1,"tau":0.5,"timeout":64}`
  - Presto 900 episodes: 1.567. Course baseline (c16 tau0.25): 1.364.
  - athena SEARCH, sample 0: 1.57 -> `results/commit_screen/df-smwm-c1-sigma04.policy.goal.candidates32_execute1_generate16_tau0.5_timeout64.val-t4.wm-smwm-c3-model.scripted-val300-every80.seed100000-n100-h1795.json`
  - athena HOLDOUT: `results/rsi/base_holdout/` (launched during setup)
- CURRENT BEST: BEST2 = BEST0 + temp 0.5 (accepted 09:39): HOLDOUT 2.03 (results/rsi/hold_temp05), SEARCH 1.91 (results/rsi/scrB). Previous: BEST1 = agg max, HOLDOUT 1.685.

## What is already known (do not repeat)
- tau (switch threshold, c16): 0.25 1.33, 0.4 1.45, 0.6 1.41, 0.8 1.28, 1.0 1.08. With c32: 0.3 1.45, 0.4 1.47, 0.5 1.50 (Presto, 900 ep). tau 0.5 best; not re-tuned since timeout/commit were added.
- candidates: 16 -> 32 +0.17; 64 ~ same as 32 but 2x slower.
- timeout (blocks stuck on one subgoal before skipping): 48 +0.03, 64 +0.07, 96 +0.01. 64 kept.
- lookahead 1/2 (score against later subgoals, agg last/mean): much worse (-0.5 to -0.66). Don't retry the same form.
- wrist_w (decoded wrist-position cost toward scripted wrist pose): 0.03/0.1/0.3 all -0.15 to -0.20. Abandoned.
- release gate (`gate`): only covers a small fraction of failures; low priority.
- commit (keep previous plan's remainder as an extra candidate; switch only if new cost < (1-commit)*kept cost), athena SEARCH n100:
  0.02 -0.03, 0.05 -0.01, 0.1 +0.01, 0.2 +0.07 [-0.17,+0.32]. Kept plan wins ~70-79% of replans. Monotone trend -> try 0.3/0.5 (and with tau re-tuned).
- Candidate choice is fragile: top-1 vs top-2 margin median 6%, below world-model 1-block error (~49% of real motion). Median candidate is 50% worse than best. Suggests averaging/elite methods (MPPI/CEM) or commitment, not finer argmin.
- Failures: grasp height/xy precision (planner grasp xy sd 1.9 cm vs scripted 0.4 cm), 8.5 cm boxes fail ~70% on towers, towers lose height after placement in 24% of episodes (56% of those that reached >=3). Hand contacts with tower predict failure (AUC 0.75).

## Idea queue (user's list + notes; reorder freely, mark done/abandoned)
1. Commit stronger: 0.3, 0.5 (+ tau 0.4/0.6 with commit).
2. CEM/MPPI refinement: sample policy chunks, take elites (top-k by cost), resample around them (noise in normalized action space, or re-run policy sampling conditioned/warm-started), 2-3 iterations; or MPPI weighted average of top-k chunks with temperature. Watch speed.
3. Subgoal switching criteria: relative progress (d/d_start), require K consecutive blocks under tau, skip-ahead when closer to g_{m+1} than g_m, adaptive timeout.
4. Fall detection / back-off: latent jump or sudden distance increase -> go back to previous subgoal (index-1) and retry.
5. Trajectory scoring: weighted sum over intermediate predicted latents (not only last), e.g. min over horizon or discounted; pass-through g_m then g_{m+1} (careful: lookahead failed).
6. Uncertainty / smoothness penalty: penalize candidates whose rollout is far from data (e.g. ensemble of noise draws, latent jump size), or action jerk.
7. execute / generate trade-off: execute 2 with commit, generate 12/20.
8. More candidates only if a cheaper method can't help (64 = 2x time).

## Log
(append: time, what was launched/decided, results with CI, next step)
- setup (04:52 EST Nov 28): launched base_holdout (BEST0 on HOLDOUT, 20 workers, ~45 min). Tooling committed. Loop not started yet.
- 04:53: launched commit_hi (SEARCH, commit 0.3 and 0.5, 16 workers) in parallel with base_holdout. RAM 60/125 GB before.
- 05:39: implemented (uncommitted, pending equivalence check) options refine (CEM via policy SDEdit resampling around elites), elite_mean (mean of top-k chunks as extra candidate), skip_ahead (advance subgoal when closer to g_{m+1} than g_m, normalized). evaluate.py logs ahead count. Smoke (n2, shared GPU): elite_mean 4 -> 3,2 boxes, 534 s agent/ep; refine 1 -> 2,1, 622 s/ep (base alone ~241 s/ep; 3 jobs sharing GPU roughly double time). refine 1 costs ~+17% vs elite_mean.
- note: EGLError at process exit is harmless shutdown noise (Renderer.__del__). RAM: 36 workers + smoke = ~105/125 GB -> keep total workers <= 36.
- free (no code) ideas also queued: agg max / agg mean with lookahead 0 (= min distance along predicted trajectory / mean distance), never tested (sweep3 only tried them with lookahead >= 1).
- 05:49: equivalence OK (default and commit 0.2: 0/100 mismatching actions vs frozen old code). Committed refine/elite_mean/skip_ahead. Launched smoke_skip (skip_ahead 1, agg max lookahead 0).
- 06:05: base_holdout done: BEST0 on HOLDOUT n200 = 1.435 (harder scenes than SEARCH 1.57). Goal 1.75 needs +0.32 on holdout. commit 0.3 SEARCH = 1.50 (-0.07 vs BEST0) -> commit trend is not monotone; commit 0.2 (+0.07) likely noise. smoke_skip: skip_ahead fires ~10-11 times/episode (a lot). Launched scrA (SEARCH, 20 workers): elite_mean 4, refine 1, agg max.
- 06:05: added options temp/temp_frac (policy sampling temperature) and metric std (z_std-standardized distance); smoke_temp launched; equiv2 check running.
- 06:32: smoke OK, committed temp/metric. Smoke n2 (scenes 100035/100038, BEST0 there = 2/1): temp 0.5 -> 4/2 (!), metric std 1/1, agg max 2/1, skip_ahead 1/1. Next: scrB = temp 0.5, temp 0.7, skip_ahead, metric std, agg mean, launched when commit_hi frees workers.
- 07:01: commit 0.5 SEARCH 1.33 (-0.24) -> commit direction closed (0.02..0.5: -0.03,-0.01,+0.01,+0.07,-0.07,-0.24). scrA elite_mean 4:
  max 1.630  diff +0.060 [-0.170, +0.290]  P(diff>0) 0.68  final diff +0.010  w/t/l 36/34/30  sec/ep 489
  scrB first launch died at start (BrokenProcessPool at 06:44, right when commit_hi ended; cause unknown, maybe transient). Relaunched scrB at 07:02 with 14 workers.
- 07:05: scrB died again at start with 14 workers (BrokenProcessPool, no worker error printed). Relaunched with 10 workers: survived startup (RAM 72->89 GB). Suspect startup race/memory; launch.sh now refuses if avail RAM < 3*W+10 GB. scrB_failed*/ dirs are dead runs.
- 07:24: scrA refine 1:
  max 1.510  diff -0.060 [-0.300, +0.180]  P(diff>0) 0.30  final diff -0.100  w/t/l 35/29/36  sec/ep 450
  -> more/denser search does not help (like c64 ~ c32). Bottleneck is scoring/model, not search breadth.
- 07:47: committed unc_w (cost += unc_w*||z_hat - z_hat_ctx1||^2). smoke unc_w 1: 1/0 boxes (BEST0 2/1) -> weight probably too high; queue unc_w 0.1/0.3.
- 07:52: unc probe (scene 100035, 149 replans): std across candidates of d 2.12 vs u 0.48, corr(d,u) -0.09; unc_w 2.8 would equalize spreads. Queued scrC (after scrA ends, 18 workers): unc_w 0.5, unc_w 1, elite_mean 8.
- 07:58: scrA agg max (lookahead 0 = min predicted distance to g_m along the 16-block rollout): SEARCH 1.75
  max 1.750  diff +0.180 [-0.100, +0.450]  P(diff>0) 0.90  final diff +0.130  w/t/l 36/35/29  sec/ep 388
  -> PROMISING (diff +0.18 >= 0.08, P 0.90 >= 0.75). Launched hold_aggmax (HOLDOUT, 18 workers). Cancelled queued scrC (unc_w/elite_mean 8) to keep GPU for the holdout; next search = agg max neighbourhood.
- 08:11: queued scrD (after hold_aggmax, 16 workers): temp 0.5 + agg max, temp 0.3, temp 0.4.
- 09:16: hold_aggmax: HOLDOUT 1.685 vs BEST0 1.435: diff +0.250 [+0.070, +0.430] P(diff>0) 1.00, final +0.195, w/t/l 87/65/48 -> ACCEPTED. CURRENT BEST = BEST1 (agg max). Goal 1.75 not reached yet (needs +0.065 more on holdout). Holdout runs used: 2 of ~6.
- 09:39: hold_temp05: HOLDOUT 2.030. vs BEST0: +0.595 [+0.410, +0.775] P 1.00, w/t/l 103/53/44. vs BEST1 (agg max): +0.345 [+0.135, +0.550] P 1.00, w/t/l 93/46/61 -> ACCEPTED, GOAL MET (2.03 >= 1.75). Loop stops. scrD (temp 0.5 + agg max, temp 0.3, temp 0.4; SEARCH) left running, results in results/rsi/scrD (~11:30), not yet analysed.

## Final report (2026-11-28 09:39 EST; START 04:53, ~4.8 h of the 12 h budget)
Goal met: BEST2 = {"candidates":32,"generate":16,"execute":1,"tau":0.5,"timeout":64,"temp":0.5}
HOLDOUT (val scenes 101-300, n200, sample seed 0, athena GPU 1):
| config        | mean max | final | >=1  | >=2  | >=3  | 4    | diff vs BEST0 [95% CI] |
| BEST0         | 1.435    | 1.215 | 88%  | 41%  | 12.5%| 2%   |                        |
| agg max       | 1.685    | 1.41  | 90%  | 57%  | 16%  | 5.5% | +0.250 [+0.070,+0.430] |
| temp 0.5      | 2.030    | 1.64  | 88.5%| 67.5%| 39.5%| 7.5% | +0.595 [+0.410,+0.775] |
SEARCH (val scenes 1-100, n100) vs BEST0 1.57: commit 0.02 -0.03, 0.05 -0.01, 0.1 +0.01, 0.2 +0.07, 0.3 -0.07, 0.5 -0.24;
  elite_mean 4 +0.06 [-0.17,+0.29]; refine 1 -0.06 [-0.30,+0.18]; agg max +0.18 [-0.10,+0.45]; temp 0.5 +0.34 [+0.03,+0.64].
Not run (dropped when temp 0.5 won): temp 0.7, skip_ahead, metric std, agg mean, unc_w 0.5/1, elite_mean 8.
Why temp works (hypothesis): lower initial flow noise gives candidates nearer the policy mode, i.e. more precise grasps/placements;
  more or denser candidates (c64, refine) did not help, so candidate quality, not quantity, was the bottleneck.
Caveats: athena GPU 1 rendering is nondeterministic (~±0.25 CI at n100); holdout CIs above are paired and exclude 0.
  Results are sample seed 0 only and on athena; confirm on Presto (deterministic, 900 episodes) before reporting.
  The holdout was used for 3 runs (base + 2 candidates), so selection bias there is small.
Code: athena planning-dev commits 77047b9, 89ecc97, d22100a, c2bdec9 (not pushed).

### 2026-11-28 12:12 scrD analysed (after loop stop)
SEARCH n100, vs temp0.5 (1.91): temp0.5+agg max 2.21 diff +0.30 [+0.05,+0.56] P 0.99 (vs BEST0 +0.64 [+0.35,+0.91]), 290 s/ep vs 199; temp0.3 1.64 diff -0.27 [-0.55,-0.01]; temp0.4 1.77 diff -0.14 [-0.41,+0.13]. temp 0.5 is the best temp of 0.3/0.4/0.5; agg max stacks with temp on search. Next: Presto 900-ep check of temp0.5 and temp0.5+agg max.

### 2026-11-28 13:14 render-device bug found and fixed
evaluate.py set MUJOCO_EGL_DEVICE_ID = CUDA index, but on athena EGL 1 = physical GPU 0 (EGL 0 = GPU 1). So every athena eval in this loop computed on GPU 1 but RENDERED on GPU 0 (~160 MiB + some util per worker). Found via nvidia-smi G processes; first hold_temp05_aggmax launch killed after ~1 min. Fix: WMP_EGL_DEVICE_MAP="1=0,0=1" in ../env.sh, read by evaluate.py (commit 2192e6d). Relaunched as hold_temp05_aggmax2: all 16 workers C+G on GPU 1, nothing of ours on GPU 0. Caveat: earlier holdout runs rendered on GPU 0, this one on GPU 1 (different render GPU, may shift results slightly).

### 2026-11-28 13:59 HOLDOUT temp0.5+agg max (hold_temp05_aggmax2, rendered on GPU 1)
2.34 vs temp0.5 2.03: +0.31 [+0.115,+0.495] P 1.00, w/t/l 90/58/52 -> ACCEPTED, new CURRENT BEST (BEST3 = BEST0 + temp 0.5 + agg max). vs BEST0 +0.905 [+0.705,+1.105]; vs agg max +0.655. 199 s/ep. Caveat: refs rendered on GPU 0. Presto 900-ep check (sweep5) running.

### 2026-11-28 17:03 Presto confirmation (sweep5, 300 val scenes x seeds 0/2/3, deterministic)
BEST0 1.567 -> temp0.5 2.007 (+0.440 [+0.342,+0.534]); temp0.5+agg max 2.246 (+0.679 [+0.576,+0.781]), +0.239 [+0.148,+0.327] vs temp0.5. >=3 boxes 15.3% -> 47.3%, 4 boxes 3.6% -> 17.4%. Presto commit 9cffa27 (not pushed).

### 2026-11-28 18:00 hold_combo launched (teammate tmin results)
Teammate report: their cost "min" (tmin) = our agg max; with tmin they found stricter tau better (c32 tau0.25 +0.32 vs tau0.5; c64 tau0.15 final, 2.14 on val300 sample seed 4 vs official 1.30). They tried temp 0.8 only (no effect). Presto busy (all 8 GPUs used by others), so HOLDOUT on athena GPU 1 (render on GPU 1), 16 workers, 5 configs, all agg max timeout64: c32 tau0.5 temp0.5 (reference, re-run for same-condition pairing), c32 tau0.25 temp0.5, c32 tau0.15 temp0.5, c64 tau0.15 temp0.5, c64 tau0.15 no temp (teammate final minus CUDA graphs). ETA ~5 h.

### 2026-11-28 18:18 user: c32 only
User dropped the c64 configs (teammate data: c64 vs c32 about +0.06..+0.09 on holdout, n.s., ~1.45x time). Watcher (tmux liu76-swap) stops hold_combo after its first 3 configs (all c32) and launches hold_c32_notemp: c32 tau0.25 agg max timeout64, no temp (teammate cheaper config minus graphs). Also porting the teammate CUDA-graph replay into agent.py as option graphs (default off).

### 2026-11-28 18:37 graphs option ported (commit f495df8)
CUDA-graph replay from teammate code, default off. equiv_check 0/100 mismatches (default path; c32 temp0.5 agg max +graphs; c16 tau0.25 +graphs; c64 tau0.15 agg max +graphs). Speed on GPU 1 shared with a 16-worker eval: c32 578->330 ms/replan (1.75x), c64 615->470 (1.3x). Use "graphs":true in future runs (identical actions).

### 2026-11-28 21:00 hold_combo + hold_c32_notemp analysed (HOLDOUT n200, all c32 agg max timeout64, rendered on GPU 1)
Same-run reference c32 tau0.5 temp0.5: 2.340 (identical mean to hold_temp05_aggmax2; w/t/l 1/198/1, so with rendering on GPU 1 repeated runs are almost bit-identical; the earlier ~70%-of-scenes nondeterminism was measured while rendering on GPU 0).
vs reference: tau0.25 temp0.5 2.225 (-0.115 [-0.275,+0.050] P 0.08); tau0.15 temp0.5 2.240 (-0.100 [-0.260,+0.065] P 0.11); tau0.25 no temp 2.050 (-0.290 [-0.515,-0.080]).
temp 0.5 at tau0.25: +0.175 [-0.040,+0.385] P 0.94. Conclusion: with temp 0.5 the stricter tau from the teammate does not help (slightly worse, n.s.); tau0.5 temp0.5 agg max stays CURRENT BEST. About 200 s/ep for all.

### 2026-11-28 official_batch launched (athena GPU 1, official protocol, for the report)
User decision: all report experiments come from one athena batch; Presto 2.246 is quoted only as a cross-machine reproduction.
`launch.sh official_batch official 20 "${CFGS[@]}"` with scripts_wmp/rsi/official_configs.sh (commit 57b8953, pushed):
300 val scenes x sample seeds 0 2 3 (900 episodes per config), 20 workers. Configs, in order:
course default {}; final c32 tau0.5 timeout64 temp0.5 agg max graphs; leave-one-out: -temp, -agg max, -timeout, tau0.25;
candidate curve: c16, c8, c64 (all with the rest of the final config). graphs on everywhere except the course default.
Smoke test (2 scenes each) passed; agent_s per episode with the GPU nearly idle: default 17.7 s, c8 10.5, c16 12.3, c32 15.5-16.2, c64 27.5.
Do not commit on athena while this runs: evaluate.py stamps the repo HEAD (not the frozen src copy) into each JSON.

## 2026-11-30 03:15 perturbation experiment (results/rsi/perturb, search split = 100 val scenes, sample seed 0)
pix_noise=4: +-1 on one channel of 4 random pixels per frame before encoding (measurement only, default off; agent.py change uncommitted, frozen in perturb/src).
- final config: pix_seed1 2.20, pix_seed2 1.97; unperturbed (official seed 0, same scenes) 2.17.
  max_placed differs between pix seeds on 71% of scenes (mean |d| 1.03); unperturbed vs pix1/pix2: 67% / 69%.
  Reference: changing the policy sample seed (0 vs 2, 2 vs 3) changes 77% / 78% of scenes. Per-scene sd: 0.87 across pixel variants vs 0.95 across sample seeds.
- BEST0+graphs (no temp, agg last): 1.60 / 1.50, differs on 61% of scenes.
- final - BEST0 under noise (mean of 2 pix seeds, scene bootstrap): +0.54 [0.29, 0.77].
Conclusion: the final config does not remove the sensitivity (a 4-pixel 1-LSB change randomises the per-scene outcome almost as much as a new sample seed), but its mean advantage holds under the noise.

## 2026-11-30 23:00 replay probe at stalls (scripts_wmp/replay_probe.py, replay_detail.py; results/replay/)
Final config. Record one episode per (scene, sample seed), then at the first long stall after the last placement restore the
sim and execute all 32 candidate chunks open-loop (16 blocks), scoring them with the planner rule on TRUE latents.
Runs: 100098 s0/s2/s3, 102536 s0, 103224 s0 (stuck at 1 box on all seeds), 100078 s0 (third box; 100078 places the
2nd box on all seeds with the final planner, so the slide-9 example only applies to earlier planners).
- Ranking is not the bottleneck: 86 stall decisions, the pick is the true best in 50 (top-3 in 66), median Spearman 0.87.
- While the hand holds the next box (7 decisions in 3 runs): 0/224 candidates still hold it after 16 blocks, 0/224 stack it,
  yet 184/224 come within the subgoal threshold on true latents (hand pose matches, box does not). replay_detail: every
  candidate releases the box 34-42 cm from the tower top and it ends on the table.
- After the box is lost (79 decisions): no candidate reaches the subgoal in 66; none stacks.
- Control (run-up to the first placement): 495/512 candidates stack box 1.
Reading: proposal failure (policy never carries the 2nd/3rd box over the tower) plus a subgoal test that is satisfied
by the hand pose alone; not a world-model ranking failure.
