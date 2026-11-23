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
        self.last_z = z  # raw (unnormalised) latent of this frame, for data logging
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        if not self.queue:
            ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            blocks = self.policy.sample(torch.stack(ctx)[None], self.generate, self.n_steps, self.lag,
                                        self.generator)[0, :self.execute].cpu().numpy()
            raw = np.clip(blocks*self.a_std+self.a_mean, -1, 1).reshape(-1, STRIDE, RAW_ACTION_DIM)
            self.queue = list(raw)
        return self.queue.pop(0)



# Plan modes recorded in GoalPlanningAgent.trace (one entry per replanning step).
#   guided    : plan towards the active subgoal g_m
#   exhausted : (-recover only) no subgoal left to chase -> pure policy for the rest of the episode
MODES = ('guided', 'exhausted')
POLICY_MODES = ('exhausted',)

# Subgoal frame types for the -recover planners (from hand-state labels h_j, c_j of each subgoal).
FREE, GRASP, CARRY, PLACE = 'free', 'grasp', 'carry', 'place'


def frame_types(hold, contact):
    """Type of each subgoal: carry if held (h=1); place if in contact and the previous one was held;
    grasp if in contact otherwise; free if no contact."""
    types = []
    for j, (h, c) in enumerate(zip(hold, contact)):
        if h:
            types.append(CARRY)
        elif c and j and hold[j-1]:
            types.append(PLACE)
        elif c:
            types.append(GRASP)
        else:
            types.append(FREE)
    return types


def segments(types):
    """Split subgoals into per-box segments. Returns (segs, seg_of): segs is a list of dicts
    {start, end, first_carry, approach} and seg_of[j] the segment of subgoal j (-1 for free frames).
    A segment starts at a grasp/carry frame that follows a free/place frame (or the first frame) and
    runs over its grasp, carry and place frames; approach is the free frame right before it (the hand
    moving towards that box), or its first frame if there is none."""
    segs, seg_of = [], [-1]*len(types)
    for j, t in enumerate(types):
        if t == FREE:
            continue
        new = t in (GRASP, CARRY) and (j == 0 or types[j-1] in (FREE, PLACE))
        if new or not segs:
            if t == PLACE and not segs:   # a lone place frame at the start: treat as free
                continue
            approach = j-1 if j > 0 and types[j-1] == FREE else j
            segs.append(dict(start=j, end=j, first_carry=None, approach=approach))
        s = segs[-1]
        s['end'] = j
        if t == CARRY and s['first_carry'] is None:
            s['first_carry'] = j
        seg_of[j] = len(segs)-1
    return segs, seg_of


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

    Failure recovery (recover=True). Every subgoal gets hand-state labels h_j (box lifted and held)
    and c_j (hand pressing a box), from probes on its latent (recover_labels='probe') or given
    ground truth (reset(..., goal_labels=(h, c)), 'oracle'), and a type free/grasp/carry/place
    (frame_types); consecutive grasp/carry/place frames form one segment per box (segments). Each
    step, with H, C the current hand state (probes on z_k, or step(frame, truth=(h, c)) for the
    oracle), each debounced (changes only after 2 consecutive agreeing frames):
      if H and type[m] in (grasp, carry): segment(m).had_hold = True
      if type[m] in (free, grasp) and H just became 1 (a box was lifted; a box still carried from
                                                the previous segment does not count):
                                                catch up: m <- first carry frame of the first
                                                not-abandoned segment from here on
      elif type[m] == carry and had_hold and not H and not C:
                                                box gone (dropped, or placed while the index lags):
                                                abandon the segment, m <- approach frame of the next
                                                not-abandoned segment (logged as reason 'lost')
      elif type[m] == place and not C:          released (placed or dropped): same jump
      then the tau advance, except that it may not enter a carry frame while not H.
    When no segment is left to jump to, the agent runs the pure policy (the abandoned boxes are
    left to the policy).
    """

    guided = False  # True when _propose steers samples towards the goal (DPS, noise-opt)
    recover, recover_labels, probes = False, 'probe', None  # failure recovery off by default

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, scoring='endpoint',
                 recover=False, recover_labels='probe', probe_holding=None, probe_contact=None, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.scoring = scoring
        self.recover, self.recover_labels = recover, recover_labels
        self.probes = None
        if recover and recover_labels == 'probe':
            from assignment.training.planning.probe import HoldingProbe
            if not (probe_holding and probe_contact):
                raise ValueError('recover with probe labels needs probe_holding and probe_contact')
            self.probes = (HoldingProbe(probe_holding, device), HoldingProbe(probe_contact, device))
        elif recover and recover_labels != 'oracle':
            raise ValueError(f"recover_labels must be 'probe' or 'oracle', got {recover_labels!r}")
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None, goal_labels=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        self.exhausted, self.calls, self.trace = False, 0, []
        self.goal_events, self.mode, self.reach_trace, self._z, self._advances = [], 'guided', [], None, []
        self.recover_trace, self.last_event = [], {}
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)
            if self.recover:
                self._init_recover(goal_labels)

    # ---- failure recovery ---------------------------------------------------------------------

    def _probe(self, z):
        """(p_hold, p_contact, raw_hold, raw_contact) for latents z (n, d)."""
        ph, pc = (p.prob(z[:, None]) for p in self.probes)
        return ph, pc, ph >= self.probes[0].threshold, pc >= self.probes[1].threshold

    def _init_recover(self, goal_labels):
        if goal_labels is not None:
            h, c = (np.asarray(x).astype(bool).tolist() for x in goal_labels)
            self.goal_label_probs = None
        elif self.probes is not None:
            ph, pc, h, c = self._probe(self.goals)
            h, c = h.tolist(), c.tolist()
            self.goal_label_probs = (ph.tolist(), pc.tolist())
        else:
            raise ValueError("recover_labels='oracle' needs reset(..., goal_labels=(hold, contact))")
        if len(h) != len(self.goals):
            raise ValueError(f'{len(h)} goal labels for {len(self.goals)} subgoals')
        self.goal_hold, self.goal_contact = h, c
        self.types = frame_types(h, c)
        segs, self.seg_of = segments(self.types)
        self.segs = [dict(s, had_hold=False, abandoned=False) for s in segs]
        self.H = self.C = None
        self._raw = {'H': [], 'C': []}
        self._blocked = False

    def _debounce(self, key, raw, current):
        hist = self._raw[key] = (self._raw[key]+[bool(raw)])[-2:]
        if current is None:
            return bool(raw)
        if len(hist) == 2 and hist[0] == hist[1] != current:
            return hist[1]
        return current

    def _event(self, kind, frm, to, **extra):
        self.goal_events.append({'step': self.calls*STRIDE, 'type': kind, 'from': frm, 'to': to, **extra})
        self.last_event[kind] = self.calls

    def _segment_from(self, j):
        """Index of the segment of subgoal j, or for a free frame the first segment after it."""
        if self.seg_of[j] >= 0:
            return self.seg_of[j]
        return next((k for k, s in enumerate(self.segs) if s['start'] > j), len(self.segs))

    def _jump_next(self, s, reason):
        """Leave segment s: go to the approach frame of the next not-abandoned segment, or pure policy."""
        frm = self.index
        nxt = next((k for k in range(s+1, len(self.segs)) if not self.segs[k]['abandoned']), None)
        if nxt is None:
            self.exhausted = True
            self._event('segment_end', frm, frm, reason=reason, segment=s, next=None)
        else:
            self.index = max(self.index, self.segs[nxt]['approach'])
            self._event('segment_end', frm, self.index, reason=reason, segment=s, next=nxt)

    def _recover_update(self, z, truth):
        if truth is not None:
            raw_h, raw_c = bool(truth[0]), bool(truth[1])
            p_h, p_c = float(raw_h), float(raw_c)
        else:
            ph, pc, rh, rc = self._probe(z[None])
            p_h, p_c, raw_h, raw_c = float(ph[0]), float(pc[0]), bool(rh[0]), bool(rc[0])
        prev_h = bool(self.H)
        self.H = H = self._debounce('H', raw_h, self.H)
        self.C = C = self._debounce('C', raw_c, self.C)
        picked = H and not prev_h  # a box was just lifted (rising edge, not a box still carried)
        if not self.exhausted:
            m = self.index
            t, s = self.types[m], self.seg_of[m]
            if H and t in (GRASP, CARRY):
                self.segs[s]['had_hold'] = True
            if t in (FREE, GRASP):
                if picked:  # just lifted a box while the subgoal is still before the lift: catch up
                    k0 = self._segment_from(m)
                    k = next((k for k in range(k0, len(self.segs))
                              if not self.segs[k]['abandoned'] and self.segs[k]['first_carry'] is not None), None)
                    if k is not None and self.segs[k]['first_carry'] > m:
                        self.index = self.segs[k]['first_carry']
                        self.segs[k]['had_hold'] = True
                        self._event('catch_up', m, self.index, segment=k)
            elif t == CARRY:
                if self.segs[s]['had_hold'] and not H and not C:
                    self.segs[s]['abandoned'] = True
                    self._jump_next(s, 'lost')
            elif t == PLACE and not C:
                self._jump_next(s, 'released')
        if not self.exhausted:
            # tau advance, but never into a carry frame without a box in hand
            blocked = False
            while self.index < len(self.goals)-1:
                d = (z-self.goals[self.index]).square().sum()
                if not d < self.tau*self.gap[self.index]:
                    break
                if self.types[self.index+1] == CARRY and not H:
                    blocked = True
                    if not self._blocked:
                        self._event('advance_blocked', self.index, self.index+1,
                                    ratio=round(float(d/self.gap[self.index]), 4))
                    break
                self._advances.append((self.index, round(float(d/self.gap[self.index]), 4)))
                self.index += 1
            self._blocked = blocked
            if self.index == len(self.goals)-1 and \
                    (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
                self.exhausted = True
        self.recover_trace.append([self.calls*STRIDE, self.index, self.types[self.index], int(H), int(C),
                                   round(p_h, 3), round(p_c, 3)])

    # ---- goal index ---------------------------------------------------------------------------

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
        """Choose one chunk (generate, action_dim) of normalised actions; returns (chunk, mode)."""
        if self.recover and self.exhausted:  # nothing left to chase: pure policy
            self.last_distance = None
            return self._sample_prior(1)[0], 'exhausted'
        n = self.candidates
        blocks, pred = self._propose(n)
        if not self.guided and pred is not None:  # candidates are unguided prior samples
            self._log_reach(pred)
        best = 0
        if len(blocks) > 1:
            self.last_distance = self._score_pred(pred)
            best = int(self.last_distance.argmin())
        return blocks[best], 'guided'

    def _record_switches(self, mode):
        """Log this step's real-state advances, and a policy_on event when pure policy starts.
          advance    real state passed the tau test: g_from -> g_to (ratio = ||z-g_from||^2/gap)
          policy_on  pure policy starts (-recover: no segment left)
        The -recover planners also log catch_up / segment_end / advance_blocked (_recover_update)."""
        step = self.calls*STRIDE
        for frm, r in self._advances:
            self.goal_events.append({'step': step, 'type': 'advance', 'from': frm, 'to': frm+1, 'ratio': r})
        if mode is not None:
            if mode in POLICY_MODES and self.mode not in POLICY_MODES:
                self._event('policy_on', self.index, self.index, reason=mode)
            self.mode = mode

    @torch.no_grad()
    def step(self, frame, truth=None):
        """truth: (holding, contact) ground truth of the current hand state, used instead of the
        probes when recover_labels='oracle'."""
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.last_z = z  # raw latent of this frame, for data logging
        self._advances, self._z = [], z
        if self.recover:
            if self.recover_labels == 'oracle' and truth is None:
                raise ValueError("recover_labels='oracle' needs step(frame, truth=(holding, contact))")
            self._recover_update(z, truth if self.recover_labels == 'oracle' else None)
        else:
            self.goal_index(z)
        mode = None
        if not self.queue:
            chunk, mode = self._plan()
            # (env step at planning time, active subgoal index, mode, unused)
            self.trace.append((self.calls*STRIDE, self.index, mode, None))
            raw = np.clip(chunk[:self.execute].detach().cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        self._record_switches(mode)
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
    # TODO: failure recovery (recover=True) is not validated for noise-opt; evaluate.py rejects
    # nopt-recover / nopt-fwd-recover for now.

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
