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
#   exhausted : (-recover only) no subgoal left (last one reached, or the last box's segment was
#               left) -> pure policy for the rest of the episode
MODES = ('guided', 'exhausted')
POLICY_MODES = ('exhausted',)

# Subgoal frame types for the -recover planners (from hand-state labels h_j, c_j of each subgoal).
FREE, GRASP, CARRY, PLACE = 'free', 'grasp', 'carry', 'place'


def frame_types(hold, contact):
    """Type of each subgoal from its hand-state labels:
      carry  h=1, c=1
      place  h=0, c=1, previous subgoal h=1
      grasp  h=0, c=1, previous subgoal h=0
      free   c=0 (h=1, c=0 is not expected and also counts as free)"""
    types = []
    for j, (h, c) in enumerate(zip(hold, contact)):
        if not c:
            types.append(FREE)
        elif h:
            types.append(CARRY)
        elif j and hold[j-1]:
            types.append(PLACE)
        else:
            types.append(GRASP)
    return types


def required_hold(types):
    """h_req of each subgoal: whether it can only be reached with a box in hand (carry, place)."""
    return [t in (CARRY, PLACE) for t in types]


DEFAULT_HOLDING_PROBE = Path(__file__).resolve().parents[3] / 'checkpoints/probe/holding-mlp-c1.pt'


def _segment_ends(goal_hold):
    """For each subgoal m, the last subgoal index belonging to the current box's segment.

    A box's segment runs through its contiguous held stretch (goal_hold == True) plus the first
    release/post-place frame right after that stretch (where the box settles on the stack).
    """
    n = len(goal_hold)
    ends = [n - 1] * n
    for m in range(n):
        j_hold = next((j for j in range(m, n) if goal_hold[j]), None)
        if j_hold is None:
            ends[m] = n - 1
        else:
            j_end = j_hold
            while j_end + 1 < n and goal_hold[j_end + 1]:
                j_end += 1
            ends[m] = min(j_end + 1, n - 1)
    return ends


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
    ground truth (reset(..., goal_labels=(h, c)), 'oracle'), a type free/grasp/carry/place
    (frame_types) and h_req_j = type_j in (carry, place): whether g_j needs a box in hand.
    A box's segment is its grasp/carry/place frames; it ends at the last frame of its held stretch,
    and next_free(m) is the first subgoal after that stretch with h_req == 0 (usually the next
    empty-hand frame). Each step, with H, C the current hand state (probes on z_k, or
    step(frame, truth=(h, c)) for the oracle), each debounced (changes only after 2 consecutive
    agreeing frames):
      1. tau advance: m += 1 while ||z - g_m||^2 < tau * ||g_m - g_{m-1}||^2.
      2. H just became 1 and h_req[m] == 0 (box picked up while the index is still at the
         approach/grasp frames): m <- next subgoal with h_req == 1.
      3. While g_m is in a box's segment (type != free), remember whether the hand has touched a box
         (H or C). Once it has, and the hand is then empty and out of contact (not H and not C), the
         box was let go -- put down, slipped while carried, or not held on the grasp. These cannot
         be told apart and need not be: once the hand has touched the box it may have moved, so
         the rest of this box's segment is stale either way. m <- next_free(m).
    Before the hand touches anything, the planner chases g_m as usual (also a carry frame: planning
    towards it includes grasping). When no subgoal is left the agent runs the pure policy.
    """

    guided = False  # True when _propose steers samples towards the goal (DPS, noise-opt)
    scoring = 'endpoint'
    hold_probe = None
    fwd_horizon_start, fwd_bonus, fwd_hold_weight = 2, 0.05, 1.5
    recover, recover_labels, probes = False, 'probe', None  # failure recovery off by default

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, scoring='endpoint',
                 recover=False, recover_labels='probe', probe_holding=None, probe_contact=None,
                 stage_drop=0., stage_gain=0., stage_gamma=1., probe_count=None,
                 fwd_horizon_start=2, fwd_bonus=0.05, fwd_hold_weight=1.5, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.scoring = scoring
        self.fwd_horizon_start, self.fwd_bonus, self.fwd_hold_weight = fwd_horizon_start, fwd_bonus, fwd_hold_weight
        # Stage-aware selection (see _stage_terms). probe_count alone (weights 0) only logs.
        self.stage_drop, self.stage_gain, self.stage_gamma = stage_drop, stage_gain, stage_gamma
        self.stage_probes = None
        if probe_count:
            from assignment.training.planning.count_probe import CountProbe
            from assignment.training.planning.probe import HoldingProbe
            if not probe_holding:
                raise ValueError('stage scoring needs probe_holding and probe_count')
            self.stage_probes = (HoldingProbe(probe_holding, device), CountProbe(probe_count, device))
        elif stage_drop or stage_gain:
            raise ValueError('stage_drop / stage_gain need probe_count (and probe_holding)')
        self.recover, self.recover_labels = recover, recover_labels
        self.probes = None
        if recover and recover_labels == 'probe':
            from assignment.training.planning.probe import HoldingProbe
            if not (probe_holding and probe_contact):
                raise ValueError('recover with probe labels needs probe_holding and probe_contact')
            self.probes = (HoldingProbe(probe_holding, device), HoldingProbe(probe_contact, device))
        elif recover and recover_labels != 'oracle':
            raise ValueError(f"recover_labels must be 'probe' or 'oracle', got {recover_labels!r}")
        self.hold_probe = None
        if scoring == 'forward':
            if self.probes is not None:
                self.hold_probe = self.probes[0]
            elif self.stage_probes is not None:
                self.hold_probe = self.stage_probes[0]
            else:
                hp_path = Path(probe_holding) if probe_holding else DEFAULT_HOLDING_PROBE
                if hp_path.exists():
                    from assignment.training.planning.probe import HoldingProbe
                    self.hold_probe = HoldingProbe(hp_path, device)
            if self.hold_probe is not None:
                for p in self.hold_probe.model.parameters():
                    p.requires_grad_(False)
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None, goal_labels=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = self.score_gap = None
        self.goal_hold_fwd = self.goal_hold_t = self.seg_end = self._fwd_H = None
        self._fwd_raw_h, self._fwd_rising_H, self._seg_held = [], False, False
        self.exhausted, self.calls, self.trace = False, 0, []
        self.goal_events, self.mode, self.reach_trace, self._z, self._advances = [], 'guided', [], None, []
        self.recover_trace, self.last_event, self.select_trace = [], {}, []
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)
            med_gap = self.gap.median().clamp(min=1e-6)
            self.score_gap = self.gap.clamp(min=0.25*med_gap)
            if self.hold_probe is not None and self.goals.size(-1) == len(self.hold_probe.mean):
                ph = self.hold_probe.prob(self.goals[:, None])
                self.goal_hold_fwd = (ph >= self.hold_probe.threshold).tolist()
                self.goal_hold_t = torch.tensor(self.goal_hold_fwd, device=self.goals.device, dtype=torch.float32)
                self.seg_end = _segment_ends(self.goal_hold_fwd)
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
        self.h_req = required_hold(self.types)
        self.H = self.C = None
        self._raw = {'H': [], 'C': []}
        self.touched = False  # hand touched a box while g_m is in that box's segment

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

    def _next_free(self, m):
        """First subgoal after the held stretch at/after m with h_req == 0, or None."""
        k = next((j for j in range(m, len(self.goals)) if self.h_req[j]), None)
        if k is None:
            return None
        return next((j for j in range(k+1, len(self.goals)) if not self.h_req[j]), None)

    def _recover_update(self, z, truth):
        if truth is not None:
            raw_h, raw_c = bool(truth[0]), bool(truth[1])
            p_h, p_c = float(raw_h), float(raw_c)
        else:
            ph, pc, rh, rc = self._probe(z[None])
            p_h, p_c, raw_h, raw_c = float(ph[0]), float(pc[0]), bool(rh[0]), bool(rc[0])
        prev_h = self.H
        self.H = H = self._debounce('H', raw_h, self.H)
        self.C = C = self._debounce('C', raw_c, self.C)
        rising = H and prev_h is not None and not prev_h
        last = len(self.goals)-1
        # 1. tau advance
        while not self.exhausted:
            m = self.index
            r = float((z-self.goals[m]).square().sum()/self.gap[m])
            if not r < self.tau:
                break
            if m == last:
                self.exhausted = True
                break
            self._advances.append((m, round(r, 4)))
            self.index += 1
        # 2. box picked up while the index is still before the lift: catch up
        if not self.exhausted and rising and not self.h_req[self.index]:
            m = self.index
            k = next((j for j in range(m+1, last+1) if self.h_req[j]), None)
            if k is not None:
                self.index = k
                self._event('catch_up', m, k)
        # 3. box let go after the hand touched it: leave this box's segment
        if not self.exhausted:
            m = self.index
            if self.types[m] == FREE:
                self.touched = False
            elif H or C:
                self.touched = True
            elif self.touched:
                e = self._next_free(m)
                self._event('released', m, m if e is None else e, next=e)
                self.touched = False
                if e is None:
                    self.exhausted = True
                else:
                    self.index = e
        m = self.index
        r = [round(float((z-self.goals[j]).square().sum()/self.gap[j]), 3) if j <= last else None for j in (m, m+1)]
        self.recover_trace.append([self.calls*STRIDE, m, self.types[m], int(H), int(C),
                                   round(p_h, 3), round(p_c, 3), *r])

    # ---- goal index ---------------------------------------------------------------------------

    def _hold_prob(self, z):
        """Differentiable holding probability for raw latents z (..., d)."""
        hp = self.hold_probe
        return torch.sigmoid(hp.model((z - hp.mean) / hp.std)).squeeze(-1)

    def _update_fwd_hold(self, z):
        """Update debounced holding state _fwd_H from hold_probe for forward scoring."""
        if self.hold_probe is None or z.numel() != len(self.hold_probe.mean):
            self._fwd_rising_H = False
            return
        prev = self._fwd_H
        raw = bool(self.hold_probe.prob(z[None, None])[0] >= self.hold_probe.threshold)
        hist = self._fwd_raw_h = (self._fwd_raw_h + [raw])[-2:]
        if self._fwd_H is None:
            self._fwd_H = raw
        elif len(hist) == 2 and hist[0] == hist[1] != self._fwd_H:
            self._fwd_H = hist[1]
        self._fwd_rising_H = bool(self._fwd_H and prev is not None and not prev)
        if self._fwd_H:
            self._seg_held = True

    def _set_index_fwd(self, new_index):
        old_end = self.seg_end[self.index]
        self.index = new_index
        if self.seg_end[new_index] > old_end:
            self._seg_held = bool(self._fwd_H)

    def _can_advance_to(self, m, nxt, H):
        """Hand-state transition guard from subgoal m to nxt = m + 1."""
        gh = self.goal_hold_fwd
        # Do not enter a carry subgoal without a box in hand (keeps pre-grasp approach frame active)
        if gh[nxt] and not H:
            return False
        # Do not leave the last carry subgoal onto post-place empty-hand frame while still holding
        if gh[m] and not gh[nxt] and H:
            return False
        # Do not leave a carry subgoal while empty-handed unless a box was held in this segment (just placed)
        if gh[m] and not H and not self._seg_held:
            return False
        return True

    def goal_index(self, z):
        if self.scoring == 'forward' and self.goal_hold_fwd is not None:
            gh, last = self.goal_hold_fwd, len(self.goals) - 1
            H = bool(self._fwd_H)
            # Pre-lift catch-up: ONLY on a rising edge of H (a box was just picked up)
            if self._fwd_rising_H and not gh[self.index]:
                end = self.seg_end[self.index]
                k = next((j for j in range(self.index + 1, end + 1) if gh[j]), None)
                if k is not None:
                    self._event('catch_up', self.index, k)
                    self._set_index_fwd(k)
            ratio = lambda j: float((z - self.goals[j]).square().sum() / self.gap[j])
            while self.index < last:
                m = self.index
                end = self.seg_end[m]
                r_m = ratio(m)
                if r_m < self.tau and self._can_advance_to(m, m + 1, H):
                    self._advances.append((m, round(r_m, 4)))
                    self._set_index_fwd(m + 1)
                    continue
                # Allow 1-step skip within the active box segment when g_m's ball was bypassed
                if m + 1 <= end and ratio(m + 1) < self.tau and self._can_advance_to(m, m + 1, H):
                    self._event('skip', m, m + 1, ratio=round(r_m, 4), ratio_next=round(ratio(m + 1), 4))
                    self._set_index_fwd(m + 1)
                    continue
                break
            if self.index == last and (not gh[last] or H) and ratio(last) < self.tau:
                self.exhausted = True
            return self.index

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

    def _forward_window(self):
        """Active subgoal indices (at most 2, segment-bounded & hand-state consistent) for forward scoring."""
        m = self.index
        last = len(self.goals) - 1
        if self.goal_hold_fwd is None or self.seg_end is None:
            w = [m, min(m + 1, last)] if m < last else [m]
        else:
            gh = self.goal_hold_fwd
            end = self.seg_end[m]
            w = [m, m + 1] if m + 1 <= end else [m]
            if self._fwd_H is not None and len(w) == 2:
                if self._fwd_H:
                    # Box in hand: drop pre-lift empty-hand frame if the next frame is carry
                    if not gh[w[0]] and gh[w[1]]:
                        w = [w[1]]
                else:
                    # Empty hand: allow targeting the first carry frame to drive grasp+lift,
                    # and allow retracting to post-place frame right after holding at the tower,
                    # but never look past a carry frame while no box has been carried/placed
                    if gh[w[0]] and not (self._seg_held and not gh[w[1]]):
                        w = [w[0]]
        return torch.tensor(w, device=self.goals.device, dtype=torch.long)

    def _score_pred(self, pred):
        """Distance of predicted latents (n, H, d) to the active subgoal (lower is better)."""
        if self.scoring == 'forward':
            idx = self._forward_window()
            h0 = min(self.fwd_horizon_start, pred.size(1) - 1)
            pred_h = pred[:, h0:]
            gap = self.score_gap[idx] if self.score_gap is not None else self.gap[idx]
            d = (pred_h[:, :, None] - self.goals[idx][None, None]).square().sum(-1) / gap
            if self.hold_probe is not None and self.goal_hold_t is not None and self.fwd_hold_weight:
                p_h = self._hold_prob(pred_h)  # (n, H_slice)
                d = d + self.fwd_hold_weight * (p_h[:, :, None] - self.goal_hold_t[idx][None, None]).square()
            bonus = self.fwd_bonus * (idx - self.index).to(d.dtype)
            return (d.amin(dim=1) - bonus).amin(dim=1)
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
        if self.recover and self.exhausted:  # no subgoal left: pure policy
            self.last_distance = None
            return self._sample_prior(1)[0], 'exhausted'
        blocks, pred = self._propose(self.candidates)
        return self._choose(blocks, pred), 'guided'

    def _choose(self, blocks, pred):
        """Best of the candidate chunks (n, generate, action_dim) given their rollouts (or None)."""
        if not self.guided and pred is not None:  # candidates are unguided prior samples
            self._log_reach(pred)
        best = 0
        if len(blocks) > 1:
            score = self._score_pred(pred)
            stage = self._stage_terms(pred) if self.stage_probes is not None else None
            if stage is not None and (self.stage_drop or self.stage_gain):
                # penalties in units of the active subgoal's gap: dropping a box (drawdown 1) costs
                # stage_drop gaps of squared latent distance, one stage of progress earns stage_gain gaps
                score = score+self.gap[self.index]*(self.stage_drop*stage[0]-self.stage_gain*stage[1])
            self.last_distance = score
            best = int(score.argmin())
            self._log_select(pred, best, stage)
        return blocks[best]

    def _stage(self, z):
        """Soft task stage of raw latents (..., d): 2 * E[boxes in the stack] + p(box held).
        Grasp+lift: +1; placement: +1 (count +1, hold -1); drop: -1; stack collapse: -2 per box."""
        hold, count = self.stage_probes
        return 2*count.expected(z)+hold.prob(z[..., None, :])

    def _stage_terms(self, pred):
        """(drawdown, gain), each (n,), of imagined trajectories pred (n, H, d) from the real stage s0.
          S_h      stage of z_hat_h, with S_0 = s0 the stage of the current real latent
          drawdown max_h gamma^(h-1) * (max_{h'<=h} S_h' - max_{h'>=h} S_h'): the earliest stage loss that
                   is not recovered later in the horizon (a placement whose count shows up a few
                   blocks after the release is a transient dip, not a loss)
          gain     max(0, max_h min_{h'>=h} S_h' - s0): stage level held until the end of the horizon"""
        s0 = self._stage(self._z[None])[0]
        S = torch.cat([s0.expand(len(pred), 1), self._stage(pred)], 1)  # (n, H+1)
        run_max = S.cummax(1).values
        fut_max = S.flip(1).cummax(1).values.flip(1)
        fut_min = S.flip(1).cummin(1).values.flip(1)
        w = self.stage_gamma**torch.arange(S.size(1)-1, device=S.device, dtype=S.dtype)
        drawdown = ((run_max-fut_max)[:, 1:].clamp(min=0)*w).amax(1)
        gain = (fut_min[:, 1:].amax(1)-s0).clamp(min=0)
        return drawdown, gain

    def _log_select(self, pred, best, stage=None):
        """Diagnostics of the chosen candidate (read-only). Appends to self.select_trace
          [step, m, j_off, h_star, ratio_star, motion_sel, motion_med, motion_rank, reach_sel, reach_any]
        plus, with stage probes loaded,
          [s0, drawdown_sel, drawdown_min, drop_frac, gain_sel, gain_max]
        (s0 the real stage; drop_frac the fraction of candidates with drawdown > 0.5; see _stage_terms)
        over the remaining subgoals j = m..M-1, with ratios ||.||^2 / gap_j as in the tau test:
          j_off, h_star  subgoal offset j-m and horizon step (0-based block) where the chosen candidate's
                         min_{h,j} ||z_hat_h - g_j||^2 is attained ('forward' scoring's argmin)
          ratio_star     that distance / gap_j
          motion_*       max_h ||z_hat_h - z||^2 / gap_m: how far the imagined trajectory moves from the
                         current latent; _sel for the chosen one, _med median over candidates,
                         _rank fraction of candidates that move less than the chosen one (0 = stillest)
          reach_sel/any  furthest offset j-m whose ratio < tau somewhere on the chosen trajectory /
                         on any candidate (-1: none), i.e. which subgoal the WM thinks gets reached
        """
        m, G, gap = self.index, self.goals[self.index:], self.gap[self.index:]
        d = (pred[:, :, None]-G[None, None]).square().sum(-1)/gap  # (n, H, J) gap-normalised
        dmin = d.amin(dim=1)  # (n, J) min over horizon
        if self.scoring == 'forward':
            idx = self._forward_window() - m
            h0 = min(self.fwd_horizon_start, pred.size(1) - 1)
            ds_win = d[best, h0:][:, idx]
            flat = int(ds_win.argmin())
            h_rel, k_win = divmod(flat, ds_win.size(1))
            h_star, j_off = h0 + h_rel, int(idx[k_win])
            ratio_star = round(float(ds_win.reshape(-1)[flat]), 4)
        else:
            ds = d[best]
            flat = int(ds.argmin())
            h_star, j_off = divmod(flat, ds.size(1))
            ratio_star = round(float(ds.view(-1)[flat]), 4)
        motion = (pred-self._z).square().sum(-1).amax(dim=1)/self.gap[m]  # (n,)
        reached = dmin < self.tau  # (n, J)
        offs = torch.arange(reached.size(1), device=reached.device)
        furthest = torch.where(reached, offs, torch.full_like(offs, -1)).amax(dim=1)  # (n,)
        row = [
            self.calls*STRIDE, m, j_off, h_star, ratio_star,
            round(float(motion[best]), 4), round(float(motion.median()), 4),
            round(float((motion < motion[best]).float().mean()), 3),
            int(furthest[best]), int(furthest.max())]
        if stage is not None:
            dd, gain = stage
            row += [round(float(self._stage(self._z[None])[0]), 3),
                    round(float(dd[best]), 3), round(float(dd.min()), 3), round(float((dd > .5).float().mean()), 3),
                    round(float(gain[best]), 3), round(float(gain.max()), 3)]
        self.select_trace.append(row)

    def _record_switches(self, mode):
        """Log this step's real-state advances, and a policy_on event when pure policy starts.
          advance    real state passed the tau test: g_from -> g_to (ratio = ||z-g_from||^2/gap)
          policy_on  pure policy starts (-recover: no subgoal left)
        The -recover planners also log catch_up / released (_recover_update)."""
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
        probes when recover_labels='oracle'.

        Three phases, also driven separately by the batched evaluator (vec.py), which encodes many
        agents' frames and plans their chunks in shared batches:
          observe(z, truth) -> whether a new chunk is needed; _plan() -> (chunk, mode); act(chunk, mode)."""
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        if self.observe(self._encode(frame[None])[0], truth):
            return self.act(*self._plan())
        return self.act(None, None)

    def clone(self):
        """A new agent sharing this one's (frozen) networks, with its own episode state and RNG.
        Call reset() on it before use."""
        import copy
        other = copy.copy(self)
        other.generator = torch.Generator(self.device)
        other.history, other.queue = [], []
        return other

    @torch.no_grad()
    def observe(self, z, truth=None):
        """Update the episode state with the latent z of the current frame. Returns True when the
        action queue is empty, i.e. a chunk must be planned before act()."""
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.last_z = z  # raw latent of this frame, for data logging
        self._advances, self._z = [], z
        if self.scoring == 'forward':
            self._update_fwd_hold(z)
        if self.recover:
            if self.recover_labels == 'oracle' and truth is None:
                raise ValueError("recover_labels='oracle' needs step(frame, truth=(holding, contact))")
            self._recover_update(z, truth if self.recover_labels == 'oracle' else None)
        else:
            self.goal_index(z)
        return not self.queue

    @torch.no_grad()
    def act(self, chunk, mode):
        """Queue a newly planned chunk (None when observe() returned False) and return the next block."""
        if chunk is not None:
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
