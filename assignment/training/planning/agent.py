"""Closed-loop policy agent and goal-conditioned planning agent."""
import contextlib
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.training.jepa import amp_dtype
from assignment.training.training.policy import load_policy


class LatentPolicyAgent:
    """Closed-loop controller that samples action chunks from the diffusion-forcing policy.

    Call step(frame) at every block boundary (every STRIDE=5 control steps) with the tiled
    (128, 256, 3) uint8 RGB frame; returns the (STRIDE, 25) float32 raw actions in [-1, 1]
    for that block.
    """

    def __init__(self, policy_path, device='cuda', generate=None, execute=1, n_steps=10, lag=0, seed=0,
                 world_model=None):
        from assignment.training.training.jepa import load_model
        self.policy, info = load_policy(policy_path, device)
        wm_path = Path(world_model or info['encoder'])
        if not wm_path.exists():
            raise FileNotFoundError(
                f"World-model checkpoint not found at '{wm_path}'. Pass world_model='path/to/model.pt' "
                f"or set ckpt['info']['encoder'] in '{policy_path}' to your local world-model file."
            )
        self.encoder, _ = load_model(wm_path, device)
        self.device, self.info = str(device), info
        self._device_type = torch.device(device).type
        self._amp_dtype = amp_dtype()
        self.generate = generate or self.policy.cfg.horizon
        self.execute, self.n_steps, self.lag = execute, n_steps, lag
        if not 1 <= execute <= self.generate <= self.policy.cfg.horizon:
            raise ValueError('need 1 <= execute <= generate <= horizon')
        self.z_mean = torch.tensor(info['z_mean'], device=device)
        self.z_std = torch.tensor(info['z_std'], device=device)
        self.a_mean = np.asarray(info['action_mean'], np.float32)
        self.a_std = np.asarray(info['action_std'], np.float32)
        self.generator = torch.Generator(device).manual_seed(seed)
        self.reset()

    def _autocast(self):
        if self._device_type == 'cuda':
            return torch.autocast('cuda', self._amp_dtype)
        return contextlib.nullcontext()

    def reset(self, seed=None):
        """Start an episode. Passing a seed (e.g. the scene seed) makes the episode's samples
        independent of which episodes this agent ran before."""
        if seed is not None:
            self.generator.manual_seed(int(seed))
        self.history, self.queue = [], []

    @torch.no_grad()
    def step(self, frame):
        x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None, None]
        with self._autocast():
            z = self.encoder.encode(x)[0, 0].float()
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            blocks = self.policy.sample(torch.stack(ctx)[None], self.generate, self.n_steps, self.lag,
                                        self.generator)[0, :self.execute].cpu().numpy()
            raw = np.clip(blocks*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
            self.queue = list(raw)
        return self.queue.pop(0)


class GoalPlanningAgent(LatentPolicyAgent):
    """Test-time planner that scores candidate policy chunks with the latent world model.

    At each replanning step:
      1. Encode the current tiled RGB frame I_k into a latent z_k in R^192 and advance the
         subgoal index m whenever ||z_k - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2.
      2. Draw `candidates` chunks of `generate` action blocks from the policy.
      3. Roll each candidate chunk forward in the world model from the last C<=3 real frame
         latents (and the action blocks executed between them) to predict latents z_hat.
      4. Execute the first `execute` blocks of the candidate whose final predicted latent
         z_hat_{k+generate} is closest in squared L2 distance to the active subgoal g_m.

    Goals are an ordered subgoal sequence; the index advances monotonically
    while ||z - g_m||_2^2 < tau * ||g_m - g_{m-1}||_2^2, with g_{-1} the latent of init_frame.
    Call reset(goal_frames, init_frame, seed) per episode and step(frame) every STRIDE steps.
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, lookahead=0, agg='last', timeout=0,
                 gate=0, gate_q=.5, gate_open=.3, gate_hold=1., gate_patience=16, trace=False, wrist_w=0., wrist_decoder=None, commit=0.,
                 refine=0, refine_elite=4, refine_n=None, refine_t=.3, elite_mean=0, skip_ahead=0,
                 temp=1., temp_frac=1., metric='l2', unc_w=0., graphs=False, pix_noise=0, pix_seed=0, consensus=0, **kwargs):
        """Extensions (defaults reproduce the original planner exactly):
          lookahead: also score candidates against the next `lookahead` subgoals, using a
                     normalized progress measure (see _progress) instead of raw distance to g_m.
          agg:       how per-step progress along the predicted trajectory is reduced to one
                     score: 'last' (final latent only), 'mean' (rewards getting there sooner),
                     'max' (rewards passing through a subgoal at any point).
          timeout:   if >0, force the subgoal index forward after `timeout` replanning steps
                     (blocks of STRIDE control steps) without progress.
          gate:      if 1, veto candidates that open the hand while it is holding something,
                     unless at least `gate_q` of all candidates open too (policy consensus) or
                     `gate_patience` consecutive replans were already vetoed. The planner tracks
                     its own commanded finger targets exactly as the env applies them (start at
                     the robot's open pose, add action*scale, clip to the joint limits; robot
                     constants only, no scene state). "Holding" = targets are more than
                     `gate_hold` rad (L2) from the open pose; a candidate "opens" if its first
                     executed block brings the targets more than `gate_open` rad closer to it.
          trace:     record per-replan gate statistics in self.trace (for diagnostics).
          wrist_w:   if >0, add a wrist-geometry term to the candidate cost:
                       cost = ||z_hat - g_m||^2 / gap_m + wrist_w * ||w_end - w(g_m)||^2 [cm^2]
                     w(.) is a linear decoder from a frame latent to the commanded wrist position
                     (`wrist_decoder`, an .npz with W (192, 3), b (3,), fit on the agent's own
                     rollouts with its own commanded wrist targets as labels). w_end is the wrist
                     position the candidate chunk commands: w(z_now) plus the chunk's wrist deltas,
                     integrated exactly as the env applies them (scale, joint-limit clipping).
          commit:    if >0, keep the unexecuted remainder of the previously chosen chunk as an extra
                     candidate (padded with 'hold still' blocks to `generate`), and switch to a new
                     candidate only if its cost is below (1 - commit) * the kept plan's cost. The kept
                     plan is dropped when the subgoal index changes or it runs out of blocks.
          refine:    CEM-style refinement rounds (0 = off). Each round takes the `refine_elite` lowest-cost
                     chunks so far and draws `refine_n` (default: candidates) new chunks near them with the
                     policy itself (SDEdit: noise an elite to flow time `refine_t`, x_t = (1-t) a + t eps,
                     then integrate the policy back to t=0), scores them, and adds them to the pool.
                     The argmin is taken over the whole pool. Samples stay on the policy's manifold.
          elite_mean: if k>0, add the mean of the k lowest-cost chunks (normalized action space) as one
                     extra candidate (MPPI-like averaging of near-tied elites).
          skip_ahead: if 1, also advance the subgoal index while the current latent is closer to g_{m+1}
                     than to g_m in normalized distance (||z-g||^2 / gap), i.e. g_m was passed or skipped.
          temp:      policy sampling temperature: the initial flow noise of a `temp_frac` share of the
                     candidates is scaled by `temp` (<1 = closer to the policy's mode, less diverse).
          unc_w:     if >0, add unc_w * ||z_hat - z_hat_1||^2 to the cost, where z_hat_1 is the final latent
                     predicted from the current frame alone (context 1, no past actions): a cheap proxy for
                     world-model uncertainty (predictions that depend strongly on context are less trusted).
          metric:    'l2' (squared L2 in latent space) or 'std' (squared L2 of latents standardized by the
                     policy's per-dimension z_std, so low-variance latent dimensions count more).
          graphs:    speed-up only (ported from the teammate's tmin planner): replay the frame encoder, the
                     policy denoising loop (lag=0) and the full-context world-model rollout as captured CUDA
                     graphs. Same kernels and the same noise draws, much less CPU launch overhead; one graph
                     is recorded per input shape (~1 s each, plus some GPU memory).
          pix_noise: measurement only, never part of a submitted config: before encoding each step frame,
                     add +-1 to one channel of `pix_noise` random pixels (rng seeded by pix_seed and the
                     scene seed), to imitate the 1-level MSAA rendering flips and measure how often such a
                     tiny input change alters an episode's outcome.
          consensus: if >1, take the `consensus` lowest-cost candidates and execute the one whose first
                     block is closest (squared L2, normalized actions) to their mean first block, instead of
                     the single lowest-cost one (consensus selection, after Team 32's class presentation).
        """
        super().__init__(policy_path, device, **kwargs)
        self.graphs, self._graph_cache = bool(graphs) and self._device_type == 'cuda', {}
        self.candidates, self.tau = candidates, tau
        if agg not in ('last', 'mean', 'max'):
            raise ValueError(f'unknown agg {agg!r}')
        self.lookahead, self.agg, self.timeout = int(lookahead), agg, int(timeout)
        self.gate, self.gate_q, self.gate_open = int(gate), float(gate_q), float(gate_open)
        self.gate_hold, self.gate_patience, self.tracing = float(gate_hold), int(gate_patience), bool(trace)
        self.wrist_w = float(wrist_w)
        self.commit = float(commit)
        self.refine, self.refine_elite, self.refine_t = int(refine), int(refine_elite), float(refine_t)
        self.refine_n, self.elite_mean = int(refine_n or candidates), int(elite_mean)
        self.skip_ahead = int(skip_ahead)
        self.temp, self.temp_frac = float(temp), float(temp_frac)
        self.consensus = int(consensus)
        if self.consensus > 1 and self.commit:
            raise ValueError('consensus needs commit=0')
        if metric not in ('l2', 'std'):
            raise ValueError(f'unknown metric {metric!r}')
        if metric != 'l2' and (self.lookahead or agg != 'last' or self.wrist_w):
            raise ValueError('metric std needs lookahead=0, agg=last, wrist_w=0')
        self.metric = metric
        self.unc_w = float(unc_w)
        self.pix_noise, self.pix_seed = int(pix_noise), int(pix_seed)
        if self.unc_w and (self.lookahead or agg != 'last' or self.wrist_w or metric != 'l2'):
            raise ValueError('unc_w needs lookahead=0, agg=last, wrist_w=0, metric=l2')
        if self.commit:
            if self.lookahead or agg != 'last':
                raise ValueError('commit needs lookahead=0, agg=last (costs must be non-negative)')
            # normalized block of raw zero actions = keep all joint targets where they are
            self.hold_block = torch.tensor(-self.a_mean/self.a_std, device=self.device)
        if self.wrist_w:
            if self.lookahead or agg != 'last':
                raise ValueError('wrist_w needs lookahead=0, agg=last')
            dec = np.load(wrist_decoder)
            self.w_dec = (torch.tensor(dec['W'], device=self.device), torch.tensor(dec['b'], device=self.device))
            self._hand_constants()
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.since, self.skips, self.ahead = 0, 0, 0
        if getattr(self, 'pix_noise', 0):
            self._pix_rng = np.random.default_rng([self.pix_seed, int(seed or 0)])
        self.fingers = None  # commanded finger targets, tracked once the hand constants are loaded
        if getattr(self, 'gate', 0) or getattr(self, 'tracing', False):
            self._hand_constants()
            self.fingers = self.f_open.copy()
        self.vetoes, self.vetoed, self.trace = 0, 0, []
        self.plan, self.plan_real, self.plan_index, self.kept = None, 0, -1, 0
        self.last_distance = self.goals = self.gap = None
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)
            # Floor tiny gaps (robot nearly still between two subgoals) so normalized distances stay sane.
            self.norm = self.gap.clamp_min(.25*self.gap.median())
            if getattr(self, 'wrist_w', 0):
                self.goal_wrist = self._decode_wrist(self.goals)

    def goal_index(self, z):
        start = self.index
        while self.index < len(self.goals)-1 and \
                (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
            self.index += 1
        while getattr(self, 'skip_ahead', 0) and self.index < len(self.goals)-1 and \
                (z-self.goals[self.index+1]).square().sum()/self.norm[self.index+1] < \
                (z-self.goals[self.index]).square().sum()/self.norm[self.index]:
            self.index, self.ahead = self.index+1, self.ahead+1
        if self.index != start:
            self.since = 0
        elif self.timeout and self.index < len(self.goals)-1:
            self.since += 1
            if self.since >= self.timeout:
                self.index, self.since, self.skips = self.index+1, 0, self.skips+1
        return self.index

    def _progress(self, pred):
        """Normalized subgoal progress of predicted latents pred (n, H, D) -> (n, H).

        For subgoal g_{m+j}, progress_j = j + 1 - ||z - g_{m+j}||^2 / gap_{m+j}: it is ~0 at
        g_{m-1}, 1 at g_m, 2 at g_{m+1}, ... The score is the max over j in 0..lookahead.
        """
        idx = torch.arange(self.index, self.index+self.lookahead+1, device=pred.device).clamp_max(len(self.goals)-1)
        d = (pred[:, :, None]-self.goals[idx]).square().sum(-1)  # (n, H, L+1)
        offset = (idx-self.index).float()
        return (offset+1-d/self.norm[idx]).max(-1).values

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        if getattr(self, 'graphs', False) and len(x) == 1:
            return self._graphed('encode', self._enc, x)
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    def _enc(self, x):
        with self._amp():
            return self.encoder.encode(x)[:, 0].float()

    def _amp(self):
        # Autocast's weight-cast cache must be off while capturing graphs; numerics are unchanged.
        return torch.autocast('cuda', self._amp_dtype, cache_enabled=False) if self.graphs else self._autocast()

    def _graphed(self, key, fn, *inputs):
        """fn(*inputs), replayed from a CUDA graph captured on first use for this key and input shapes."""
        if not self.graphs:
            return fn(*inputs)
        key = (key,)+tuple(tuple(x.shape) for x in inputs)
        if key not in self._graph_cache:
            static = [x.clone() for x in inputs]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    fn(*static)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fn(*static)
            self._graph_cache[key] = graph, static, out
        graph, static, out = self._graph_cache[key]
        for a, b in zip(static, inputs):
            a.copy_(b)
        graph.replay()
        return out.clone()

    @torch.no_grad()
    def _sample(self, z):
        """Candidate chunks (n, generate, A) from the policy for context z (n, C, D): policy.sample, or
        _sample_temp when temp != 1; with graphs (lag=0), the same noise draw then a replayed Euler loop."""
        if not self.graphs or self.lag:
            if self.temp == 1:
                return self.policy.sample(z, self.generate, self.n_steps, self.lag, self.generator)
            return self._sample_temp(z)
        x = torch.randn(len(z), self.generate, self.policy.cfg.action_dim, device=z.device, generator=self.generator)
        if self.temp != 1:
            x[:int(round(self.temp_frac*len(z)))] *= self.temp
        return self._graphed('sample', self._denoise, z[:1].contiguous(), x)

    def _denoise(self, z1, x):
        """DFPolicy.sample after its noise draw, for lag=0 (no host sync); z1 (1, C, D) expanded over x."""
        z, h = z1.expand(len(x), -1, -1), x.size(1)
        offset = torch.arange(h, device=x.device)*0  # same float ops as policy.sample with lag=0
        for s in range(self.n_steps):
            t_now = (1-(s-offset)/self.n_steps).clamp(0, 1)
            t_next = (1-(s+1-offset)/self.n_steps).clamp(0, 1)
            v = self.policy(z, x, t_now.expand(len(z), h)).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x

    def _rollout(self, blocks):
        """Predicted latents (n, generate, D) of candidate chunks (n, generate, A) from the last C real frames."""
        n = len(blocks)
        # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
        # and the current frame with the n candidate chunks of length `generate`.
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        if self.graphs and past and len(self.frames) == self.encoder.cfg.context:
            return self._graphed('rollout', self._wm, torch.stack(self.frames)[None], torch.stack(past)[None],
                                 blocks.contiguous())
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            return self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)

    def _wm(self, frames1, past1, blocks):
        n = len(blocks)
        acts = torch.cat([past1.expand(n, -1, -1), blocks], 1)
        with self._amp():
            return self.encoder.rollout(frames1.expand(n, -1, -1), self.encoder.action_encoder(acts), self.generate)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        if self.pix_noise:
            frame = self._perturb(frame)
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self._sample(torch.stack(pctx)[None].expand(n, -1, -1))
            best, pooled = 0, None
            if (self.refine or self.elite_mean) and n > 1:
                blocks, pooled = self._refine_pool(torch.stack(pctx)[None], blocks, goal, z)
                n = len(blocks)
            carry = bool(self.commit) and n > 1 and self.plan is not None and self.plan_index == self.index
            if carry:  # previous plan's remainder becomes candidate n (the last one)
                kept = self.plan[:self.plan_real]
                pad = self.hold_block.to(blocks.dtype)[None].expand(self.generate-len(kept), -1)
                blocks = torch.cat([blocks, torch.cat([kept, pad])[None]], 0)
                n += 1
            if n > 1:
                if pooled is None:
                    self.last_distance = self._score(blocks, goal, z)
                else:
                    self.last_distance = torch.cat([pooled, self._score(blocks[-1:], goal, z)]) if carry else pooled
                best = int(self.last_distance.argmin())
                if self.consensus > 1 and not carry:
                    top = self.last_distance.argsort()[:min(self.consensus, n)]
                    first = blocks[top, 0].float()
                    best = int(top[(first-first.mean(0)).square().sum(-1).argmin()])
                if carry:
                    new = int(self.last_distance[:-1].argmin())
                    best = new if self.last_distance[new] < (1-self.commit)*self.last_distance[-1] else n-1
                    self.kept += best == n-1
            if (self.gate or self.tracing) and n > 1:
                best = self._release_gate(blocks, best)
            if self.commit:
                real = (self.plan_real if carry and best == n-1 else self.generate)-self.execute
                self.plan = blocks[best, self.execute:].detach() if real > 0 else None
                self.plan_real, self.plan_index = real, self.index
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        if self.fingers is not None:
            self.fingers = self._advance_fingers(self.fingers, block[None, :, 3:])[0]
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block

    def _perturb(self, frame):
        """+-1 on one channel of pix_noise random pixels (see pix_noise)."""
        f = np.array(frame, dtype=np.int16)
        h, w, c = f.shape
        r = self._pix_rng
        i, j, k = r.integers(0, h, self.pix_noise), r.integers(0, w, self.pix_noise), r.integers(0, c, self.pix_noise)
        f[i, j, k] += r.choice(np.array([-1, 1], np.int16), self.pix_noise)
        return np.clip(f, 0, 255).astype(np.uint8)

    def _score(self, blocks, goal, z):
        """Cost of each candidate chunk (n, generate, A) under the world model (lower is better)."""
        n = len(blocks)
        pred = self._rollout(blocks)
        if self.lookahead == 0 and self.agg == 'last':
            if self.metric == 'std':
                return ((pred[:, -1].float()-goal)/self.z_std).square().sum(-1)
            d = (pred[:, -1].float()-goal).square().sum(-1)
            if self.unc_w and len(self.frames) > 1:
                with self._autocast():
                    pred1 = self.encoder.rollout(self.frames[-1][None, None].expand(n, -1, -1),
                                                 self.encoder.action_encoder(blocks), self.generate)
                d = d+self.unc_w*(pred[:, -1].float()-pred1[:, -1].float()).square().sum(-1)
            if self.wrist_w:
                d = d/self.norm[self.index]+self.wrist_w*self._wrist_cost(z, blocks)
            return d
        prog = self._progress(pred.float())
        score = prog[:, -1] if self.agg == 'last' else prog.mean(1) if self.agg == 'mean' else prog.max(1).values
        return -score

    def _sample_temp(self, z):
        """policy.sample (same Euler schedule) with the initial noise of a share of rows scaled by temp."""
        h, pol = self.generate, self.policy
        x = torch.randn(len(z), h, pol.cfg.action_dim, device=z.device, generator=self.generator)
        k = int(round(self.temp_frac*len(z)))
        x[:k] *= self.temp
        offset = torch.arange(h, device=z.device)*self.lag
        for s in range(self.n_steps+(h-1)*self.lag):
            t_now = (1-(s-offset)/self.n_steps).clamp(0, 1)
            t_next = (1-(s+1-offset)/self.n_steps).clamp(0, 1)
            if not (t_now > t_next).any():
                continue
            v = pol(z, x, t_now.expand(len(z), h)).float()
            x = x+(t_next-t_now)[None, :, None]*v
        return x

    def _resample(self, pctx, parents):
        """Policy samples near `parents` (n, generate, A): noise to flow time refine_t, integrate back to 0."""
        k = max(1, round(self.refine_t*self.n_steps))
        t0 = k/self.n_steps
        eps = torch.randn(parents.shape, device=parents.device, generator=self.generator)
        x = (1-t0)*parents.float()+t0*eps
        zc = pctx.expand(len(x), -1, -1)
        for i in range(k):
            t_now, t_next = (k-i)/self.n_steps, (k-i-1)/self.n_steps
            v = self.policy(zc, x, torch.full((len(x), self.generate), t_now, device=x.device)).float()
            x = x+(t_next-t_now)*v
        return x.to(parents.dtype)

    def _refine_pool(self, pctx, blocks, goal, z):
        """CEM-style refinement and/or elite averaging (see __init__); returns (pool, costs)."""
        cost = self._score(blocks, goal, z)
        for _ in range(self.refine):
            elite = cost.topk(min(self.refine_elite, len(cost)), largest=False).indices
            reps = -(-self.refine_n//len(elite))
            parents = blocks[elite].repeat_interleave(reps, 0)[:self.refine_n]
            new = self._resample(pctx, parents)
            blocks, cost = torch.cat([blocks, new]), torch.cat([cost, self._score(new, goal, z)])
        if self.elite_mean:
            elite = cost.topk(min(self.elite_mean, len(cost)), largest=False).indices
            mean = blocks[elite].float().mean(0, keepdim=True).to(blocks.dtype)
            blocks, cost = torch.cat([blocks, mean]), torch.cat([cost, self._score(mean, goal, z)])
        return blocks, cost

    def _hand_constants(self):
        """Robot constants (identical in every scene): joint limits, action scale, finger open pose."""
        if hasattr(self, 'f_open'):
            return
        from cube_pick.varied_boxes import VariedBoxEnv
        env = VariedBoxEnv(seed=0, resolution=16)
        self.f_low, self.f_high = env.low[3:].copy(), env.high[3:].copy()
        self.f_scale, self.f_open = env.action_scale[3:].copy(), env.targets[3:].copy()
        self.w_low, self.w_high, self.w_scale = env.low[:3].copy(), env.high[:3].copy(), env.action_scale[:3].copy()
        env.close()

    def _decode_wrist(self, z):
        """Latent(s) (..., 192) -> estimated commanded wrist position (..., 3) in metres."""
        return z.float()@self.w_dec[0]+self.w_dec[1]

    def _wrist_cost(self, z, blocks):
        """Squared distance [cm^2] between each candidate's commanded end wrist position and the
        decoded wrist position of the active subgoal."""
        raw = np.clip(blocks.float().cpu().numpy()*self.a_std+self.a_mean, -1, 1)
        raw = raw.reshape(len(raw), -1, RAW_ACTION_DIM)[:, :, :3]
        w = np.broadcast_to(self._decode_wrist(z).cpu().numpy(), (len(raw), 3)).copy()
        for k in range(raw.shape[1]):
            w = np.clip(w+raw[:, k]*self.w_scale, self.w_low, self.w_high)
        target = self.goal_wrist[self.index].cpu().numpy()
        return torch.from_numpy(np.square((w-target)*100).sum(-1)).to(self.device)

    def _advance_fingers(self, targets, raw):
        """Apply raw finger actions (n, steps, 22) to targets (22,) or (n, 22) like the env does."""
        t = np.broadcast_to(targets, (raw.shape[0], raw.shape[2])).copy()
        for k in range(raw.shape[1]):
            t = np.clip(t+np.clip(raw[:, k], -1, 1)*self.f_scale, self.f_low, self.f_high)
        return t

    def _release_gate(self, blocks, best):
        """Release gate (see __init__); returns the possibly re-chosen candidate index."""
        raw = np.clip(blocks[:, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
        raw = raw.reshape(len(raw), -1, RAW_ACTION_DIM)[:, :, 3:]
        closure = float(np.linalg.norm(self.fingers-self.f_open))
        after = np.linalg.norm(self._advance_fingers(self.fingers, raw)-self.f_open, axis=1)
        opening = closure-after  # >0: candidate moves the fingers back toward the open pose
        releasing = opening > self.gate_open
        frac = float(releasing.mean())
        holding = closure > self.gate_hold
        veto = bool(self.gate and holding and releasing[best] and frac < self.gate_q
                    and self.vetoes < self.gate_patience and not releasing.all())
        if veto:
            cost = self.last_distance.detach().float().cpu().numpy().copy()
            cost[releasing] = np.inf
            new = int(cost.argmin())
            self.vetoes, self.vetoed = self.vetoes+1, self.vetoed+1
        else:
            new = best
            if not (holding and releasing[best]):
                self.vetoes = 0
        if self.tracing:
            self.trace.append((closure, frac, float(opening[best]), float(opening[new]), veto))
        return new
