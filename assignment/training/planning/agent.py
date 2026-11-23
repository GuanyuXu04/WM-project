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



# Plan modes recorded in GoalPlanningAgent.trace (one entry per replanning step).
#   guided    : chase the active subgoal g_m (no reachability gating, or g_m reachable)
#   back      : g_m unreachable, fell back to g_{m-1} (variant B only), then guided
#   skip      : g_m (and g_{m-1} for B) unreachable, jumped to the nearest reachable later subgoal
#   stuck     : no subgoal reachable -> pure policy (first unguided prior sample)
#   exhausted : the last subgoal has been reached -> pure policy for the rest of the episode
MODES = ('guided', 'back', 'skip', 'stuck', 'exhausted')
POLICY_MODES = ('stuck', 'exhausted')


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

    Reachability gating (reach='A' or 'B'): before planning, `candidates` unguided prior chunks
    are rolled out in the world model, and subgoal g_j counts as reachable if some imagined latent
    gets within tau_reach * gap_j of it, i.e. min_{b,t} ||z_hat_t^(b) - g_j||^2 < tau_reach*gap_j
    (the real-state advancement test applied to imagined states, with its own threshold). Then:
      g_m reachable                          -> keep m, plan towards g_m
      (B only) else g_{m-1} reachable        -> m <- m-1, plan towards it
      else some later g_j reachable          -> m <- smallest such j (skip), plan towards it
      else                                   -> pure policy: execute the first prior sample
    Once the last subgoal is reached by the real state, the agent runs the pure policy.
    For the unguided planner the probe chunks are the candidates (no extra cost); for guided
    subclasses (DPS) the probe is used only for the reachability test and never executed while
    a subgoal is active, so the candidate pool matches the ungated planner.
    """

    guided = False  # True when _propose steers samples towards the goal (DPS, noise-opt)

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, scoring='endpoint',
                 reach=None, tau_reach=None, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        if reach not in (None, 'A', 'B'):
            raise ValueError(f"reach must be None, 'A' or 'B', got {reach!r}")
        self.candidates, self.tau = candidates, tau
        self.scoring = scoring
        self.reach = reach
        self.tau_reach = tau if tau_reach is None else tau_reach
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.exhausted, self.calls, self.trace = False, 0, []
        # Switch log (see _record_switches): goal_events, effective mode at the last plan, highest
        # index reached, rebound count, and bookkeeping for the current step / policy stretch.
        self.goal_events, self.mode, self.max_index, self.rebounds = [], 'guided', 0, 0
        self.last_skip_call, self._policy_start, self._advances, self._ratios = None, None, [], None
        self.last_rebound_call, self.reach_trace, self._z = None, [], None
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)

    def goal_index(self, z):
        while self.index < len(self.goals)-1:
            d = (z-self.goals[self.index]).square().sum()
            if not d < self.tau*self.gap[self.index]:
                break
            self._advances.append((self.index, round(float(d/self.gap[self.index]), 4)))
            self.index += 1
        if self.index == len(self.goals)-1 and \
                (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
            self.exhausted = True
        return self.index

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    # ---- shared planning helpers -------------------------------------------------------------

    def _policy_context(self, n):
        pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
        return torch.stack(pctx)[None].expand(n, -1, -1)

    def _sample_prior(self, n):
        """n unguided chunks (n, generate, action_dim) from the diffusion policy."""
        return self.policy.sample(self._policy_context(n), self.generate, self.n_steps, self.lag, self.generator)

    @torch.no_grad()
    def _predict(self, blocks):
        """World-model rollout of chunks (n, generate, action_dim) -> latents (n, generate, d).

        Pairs the C-1 earlier context frames with the C-1 blocks executed after them, and the
        current frame with the candidate chunks."""
        n = len(blocks)
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
        return pred.float()

    def _score_pred(self, pred):
        """Distance of predicted latents (n, H, d) to the active subgoal (lower is better)."""
        if self.scoring == 'forward':
            remaining = self.goals[self.index:]
            d = (pred[:, :, None]-remaining[None, None]).square().sum(-1)
            return d.min(dim=2).values.min(dim=1).values
        return (pred[:, -1]-self.goals[self.index]).square().sum(-1)

    def _propose(self, n):
        """Candidate chunks and their predicted latents (None when not needed)."""
        blocks = self._sample_prior(n)
        return blocks, (self._predict(blocks) if n > 1 else None)

    def _reselect(self, pred):
        """Reachability gating on prior rollouts `pred`; may move self.index. Returns (mode, ratio)
        where ratio = min_{b,t} ||z_hat - g_m||^2 / gap_m for the pre-gating index m."""
        m = self.index
        r = (pred[:, :, None]-self.goals[None, None]).square().sum(-1).amin(dim=(0, 1))
        ok = (r < self.tau_reach*self.gap).tolist()
        self._ratios = (r/self.gap).tolist()
        ratio = self._ratios[m]
        if self.exhausted:
            return 'exhausted', ratio
        if ok[m]:
            return 'guided', ratio
        if self.reach == 'B' and m > 0 and ok[m-1]:
            self.index = m-1
            return 'back', ratio
        later = [j for j in range(m+1, len(ok)) if ok[j]]
        if later:
            self.index = later[0]
            return 'skip', ratio
        return 'stuck', ratio

    def _log_reach(self, pred):
        """Diagnostics for calibrating reachability signals (read-only: no RNG, no state change).

        pred: rollouts (n, H, d) of unguided prior samples. Appends to self.reach_trace
          [step, m, real_m, r_prev, r_m, r_next, r1_m, tstar_m]
        all distances squared and divided by that subgoal's gap ||g_j - g_{j-1}||^2:
          real_m  ||z - g_m||^2 for the current real latent z (the advancement test uses < tau)
          r_j     min over samples and horizon of ||z_hat - g_j||^2, j = m-1, m, m+1 (None if absent)
          r1_m    same for g_m but only the first predicted step (short-horizon reachability)
          tstar_m horizon step (0-based block) at which r_m is attained
        """
        m, G, gap = self.index, self.goals, self.gap
        idx = [j for j in (m-1, m, m+1) if 0 <= j < len(G)]
        d = (pred[:, :, None]-G[idx][None, None]).square().sum(-1).amin(dim=0)  # (H, k)
        r = (d.amin(dim=0)/gap[idx]).tolist()
        k = idx.index(m)
        rj = {j: round(v, 4) for j, v in zip(idx, r)}
        self.reach_trace.append([
            self.calls*STRIDE, m, round(float((self._z-G[m]).square().sum()/gap[m]), 4),
            rj.get(m-1), rj[m], rj.get(m+1), round(float(d[0, k]/gap[m]), 4), int(d[:, k].argmin())])

    def _plan(self):
        """Choose one chunk (generate, action_dim) of normalised actions; returns (chunk, mode, ratio)."""
        n = self.candidates
        if not self.reach:
            blocks, pred = self._propose(n)
            mode, ratio = 'guided', None
            if not self.guided and pred is not None:  # candidates are unguided prior samples
                self._log_reach(pred)
        else:
            probe = self._sample_prior(n)
            probe_pred = self._predict(probe)
            self._log_reach(probe_pred)
            mode, ratio = self._reselect(probe_pred)
            if mode in POLICY_MODES:
                self.last_distance = None
                return probe[0], mode, ratio
            if self.guided:
                # The probe only decides reachability; it never competes with the guided candidates.
                blocks, pred = self._propose(n)
            else:
                blocks, pred = probe, probe_pred
        best = 0
        if len(blocks) > 1:
            self.last_distance = self._score_pred(pred)
            best = int(self.last_distance.argmin())
        return blocks[best], mode, ratio

    def _record_switches(self, pre, mid, mode, ratio):
        """Append subgoal-switch / mode-change events of this step to self.goal_events.

        pre: index before this step's real-state check, mid: after it, self.index: after gating.
        mode: this plan's mode (None when no replanning happened this step). Event types:
          advance    real state passed the tau test: g_from -> g_to (ratio = ||z-g_from||^2/gap)
          back/skip  reachability gating moved the index (ratio_from/ratio_to = min imagined
                     distance / gap of the old and new subgoal)
          policy_on  pure policy starts (reason 'stuck' or 'exhausted'; ratio = best imagined
                     distance / gap of g_m)
          policy_off guidance resumes (duration = env steps spent in pure policy)
        An advance immediately undone by a 'back' to the same index in the same step (variant B,
        real state looks like g_{m-1} but g_m is unreachable) is not logged; it counts as a rebound.
        """
        step, post, add = self.calls*STRIDE, self.index, self.goal_events.append
        if mode == 'back' and post == pre and mid == pre+1:
            self.rebounds += 1
            self.last_rebound_call = self.calls
        else:
            for frm, r in self._advances:
                add({'step': step, 'type': 'advance', 'from': frm, 'to': frm+1, 'ratio': r})
            if mode in ('back', 'skip'):
                add({'step': step, 'type': mode, 'from': mid, 'to': post,
                     'ratio_from': round(self._ratios[mid], 4), 'ratio_to': round(self._ratios[post], 4)})
        if mode is not None:
            prev = self.mode
            if mode in POLICY_MODES and mode != prev:
                add({'step': step, 'type': 'policy_on', 'from': post, 'to': post, 'reason': mode,
                     'ratio': None if ratio is None else round(ratio, 4)})
                if prev not in POLICY_MODES:
                    self._policy_start = step
            elif mode not in POLICY_MODES and prev in POLICY_MODES:
                add({'step': step, 'type': 'policy_off', 'from': post, 'to': post,
                     'duration': step-self._policy_start})
            if mode == 'skip':
                self.last_skip_call = self.calls
            self.mode = mode
        self.max_index = max(self.max_index, post)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        pre, self._advances, self._z = self.index, [], z
        self.goal_index(z)
        mid = self.index
        if not self.queue:
            chunk, mode, ratio = self._plan()
            # (env step at planning time, active subgoal index, mode, ratio r_m/gap_m or None)
            self.trace.append((self.calls*STRIDE, self.index, mode, None if ratio is None else round(ratio, 4)))
            self._record_switches(pre, mid, mode, ratio)
            raw = np.clip(chunk[:self.execute].detach().cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        else:  # no replanning this step (execute > 1): only real-state advances can happen
            self._record_switches(pre, mid, None, None)
        self.calls += 1
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block


class GuidedGoalAgent(GoalPlanningAgent):
    """Base for agents that use differentiable world-model scoring to guide action generation.

    Disables parameter gradients on the frozen policy and world model,
    and provides a differentiable rollout + goal-distance loss for subclasses.
    """

    guided = True

    def __init__(self, policy_path, device='cuda', **kwargs):
        super().__init__(policy_path, device, **kwargs)
        for p in self.policy.parameters():
            p.requires_grad_(False)
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def _differentiable_rollout(self, emb, act_emb, steps):
        """World-model rollout that preserves the computation graph (no @torch.no_grad)."""
        ctx = self.encoder.cfg.context
        hist = emb
        for h in range(steps):
            window = hist[:, -ctx:]
            first = hist.size(1) - window.size(1)
            pred = self.encoder.predict(window, act_emb[:, first:first + window.size(1)])[:, -1:]
            hist = torch.cat([hist, pred], 1)
        return hist[:, emb.size(1):]

    def _goal_loss(self, actions, n):
        """Differentiable goal distance from normalised action blocks (B, H, action_dim)."""
        past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
        if past:
            past_t = torch.stack(past)[None].expand(n, -1, -1)
            acts = torch.cat([past_t, actions], 1)
        else:
            acts = actions
        with self._autocast():
            act_emb = self.encoder.action_encoder(acts)
            frames_t = torch.stack(self.frames)[None].expand(n, -1, -1)
            pred = self._differentiable_rollout(frames_t, act_emb, self.generate)
        return self._score_pred(pred.float()).sum()

    def _ode_step(self, x, t_tensor, z_ctx, dt):
        """Single Euler step of the rectified-flow ODE (checkpointable)."""
        with self._autocast():
            v = self.policy(z_ctx, x, t_tensor)
        return x + dt * v.float()


class DPSGoalAgent(GuidedGoalAgent):
    """Goal planner using Diffusion Posterior Sampling (DPS) guidance.

    At each ODE denoising step (when t <= guide_start), computes the Tweedie
    denoised estimate a_hat = x_t - t * v, scores it via the world model, and
    uses the normalised gradient to steer sampling toward goal-reaching actions.
    Optionally runs multiple guided candidates and picks the best.
    """

    def __init__(self, policy_path, device='cuda', candidates=4, tau=.25,
                 guide_alpha=0.1, guide_start=0.5, scoring='endpoint', **kwargs):
        super().__init__(policy_path, device, candidates=candidates, tau=tau, scoring=scoring, **kwargs)
        self.guide_alpha = guide_alpha
        self.guide_start = guide_start

    def _propose(self, n):
        z_ctx = self._policy_context(n)
        h = self.generate
        x = torch.randn(n, h, self.policy.cfg.action_dim, device=self.device, generator=self.generator)
        for s in range(self.n_steps):
            t_now = 1.0 - s / self.n_steps
            t_next = 1.0 - (s + 1) / self.n_steps
            t_tensor = torch.full((n, h), t_now, device=self.device)
            with self._autocast():
                v = self.policy(z_ctx, x, t_tensor).float()
            if t_now <= self.guide_start:
                a_hat = (x - t_now * v).detach().requires_grad_(True)
                with torch.enable_grad():
                    loss = self._goal_loss(a_hat, n)
                    loss.backward()
                grad = a_hat.grad
                grad_norm = grad.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1e-8)
                grad = grad / grad_norm
                step = 1.0 / self.n_steps
                x = x + (t_next - t_now) * v - self.guide_alpha * step * grad
            else:
                x = x + (t_next - t_now) * v
        return x, (self._predict(x) if n > 1 else None)


class NoiseOptGoalAgent(GuidedGoalAgent):
    """Goal planner using noise-space trajectory optimisation.

    Treats the deterministic rectified-flow ODE as a differentiable map
    G: a^T -> a^0 and optimises the initial noise a^T with Adam.  L2
    regularisation keeps a^T near the N(0,I) prior, constraining the
    generated actions to remain within the policy's support.
    """
    # TODO: reachability gating (reach='A'/'B') is not validated for noise-opt; evaluate.py rejects
    # nopt-rA / nopt-rB for now.

    def __init__(self, policy_path, device='cuda', candidates=4, tau=.25,
                 opt_steps=5, opt_lr=0.01, opt_lam=0.01, scoring='endpoint', **kwargs):
        super().__init__(policy_path, device, candidates=candidates, tau=tau, scoring=scoring, **kwargs)
        self.opt_steps = opt_steps
        self.opt_lr = opt_lr
        self.opt_lam = opt_lam

    def _propose(self, n):
        z_ctx = self._policy_context(n)
        h = self.generate
        a_T_init = torch.randn(n, h, self.policy.cfg.action_dim, device=self.device, generator=self.generator)
        with torch.enable_grad():
            a_T = a_T_init.clone().requires_grad_(True)
            opt = torch.optim.Adam([a_T], lr=self.opt_lr)
            for _ in range(self.opt_steps):
                opt.zero_grad()
                x = a_T
                for s in range(self.n_steps):
                    t_now = 1.0 - s / self.n_steps
                    t_next = 1.0 - (s + 1) / self.n_steps
                    t_tensor = torch.full((n, h), t_now, device=self.device)
                    x = self._ode_step(x, t_tensor, z_ctx, t_next - t_now)
                loss = self._goal_loss(x, n) + self.opt_lam * a_T.square().sum()
                loss.backward()
                opt.step()
        x = a_T.detach()
        for s in range(self.n_steps):
            t_now = 1.0 - s / self.n_steps
            t_next = 1.0 - (s + 1) / self.n_steps
            t_tensor = torch.full((n, h), t_now, device=self.device)
            with self._autocast():
                v = self.policy(z_ctx, x, t_tensor).float()
            x = x + (t_next - t_now) * v
        return x, (self._predict(x) if n > 1 else None)
