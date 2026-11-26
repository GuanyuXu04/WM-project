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
#   exhausted : (-recover, non-forward fallback) no subgoal left -> pure policy
MODES = ('guided', 'exhausted')
POLICY_MODES = ('exhausted',)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HOLDING_PROBE = PROJECT_ROOT / 'checkpoints/probe/holding-mlp-c1.pt'
DEFAULT_CONTACT_PROBE = PROJECT_ROOT / 'checkpoints/probe/contact-mlp-c1.pt'
DEFAULT_COUNT_PROBE = PROJECT_ROOT / 'checkpoints/probe/count-mlp-c1.pt'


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
      4. Execute the first `execute` blocks of the lowest-cost candidate chunk.

    Closed-loop slip/stall subgoal recovery (recover=True):
      Keeps candidate scoring 100% identical to normal goal-fwd and only switches the active
      subgoal index m when frozen latent probes (holding, contact, stack-count) confirm a failure:
        * Drop switch: after H transitions 1 -> 0 and the hand is completely out of contact
          (not H and not C) for `recover_settle_steps` frames, if CountProbe shows the stack count
          did not increase, marks stage desync and (if m is stuck on a carry subgoal) advances m
          to the next untouched box's pre-grasp subgoal.
        * Stall switch: if not H and not C and m does not advance for `recover_stall_steps` frames
          (or reaches the final subgoal before 4 boxes are stacked), switches m to the next box's
          pre-grasp subgoal.
        * Stage sync & resume: once the next box is grasped and held for 3 frames, reads the real
          stack height k in {0,1,2,3} from CountProbe, redirects m to layer (k+1)'s tower carry
          subgoal, and after retracting past post-place resumes at the next unvisited box segment.
    """

    scoring = 'endpoint'
    hold_probe = None
    contact_probe = None
    count_probe = None
    fwd_horizon_start, fwd_bonus, fwd_hold_weight = 2, 0.05, 1.5
    recover = False
    recover_settle_steps, recover_stall_steps = 10, 80

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, scoring='endpoint',
                 recover=False, probe_holding=None, probe_contact=None,
                 stage_drop=0., stage_gain=0., stage_gamma=1., probe_count=None,
                 fwd_horizon_start=2, fwd_bonus=0.05, fwd_hold_weight=1.5,
                 recover_settle_steps=10, recover_stall_steps=80, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.scoring = scoring
        self.fwd_horizon_start, self.fwd_bonus, self.fwd_hold_weight = fwd_horizon_start, fwd_bonus, fwd_hold_weight
        self.recover = recover
        self.recover_settle_steps = recover_settle_steps
        self.recover_stall_steps = recover_stall_steps
        # Stage-aware selection (see _stage_terms). probe_count alone (weights 0) only logs unless recover=True.
        self.stage_drop, self.stage_gain, self.stage_gamma = stage_drop, stage_gain, stage_gamma
        self.stage_probes = None
        if stage_drop or stage_gain:
            from assignment.training.planning.count_probe import CountProbe
            from assignment.training.planning.probe import HoldingProbe
            if not (probe_holding and probe_count):
                raise ValueError('stage_drop / stage_gain need probe_count and probe_holding')
            self.stage_probes = (HoldingProbe(probe_holding, device), CountProbe(probe_count, device))
        elif probe_count and not recover:
            from assignment.training.planning.count_probe import CountProbe
            from assignment.training.planning.probe import HoldingProbe
            if not probe_holding:
                raise ValueError('stage scoring needs probe_holding and probe_count')
            self.stage_probes = (HoldingProbe(probe_holding, device), CountProbe(probe_count, device))

        self.hold_probe = self.stage_probes[0] if self.stage_probes is not None else None
        if self.hold_probe is None and (scoring == 'forward' or recover):
            hp_path = Path(probe_holding) if probe_holding else DEFAULT_HOLDING_PROBE
            if recover and not hp_path.exists():
                raise FileNotFoundError(f'recover=True requires holding probe at {hp_path}')
            if hp_path.exists():
                from assignment.training.planning.probe import HoldingProbe
                self.hold_probe = HoldingProbe(hp_path, device)

        self.contact_probe = None
        self.count_probe = self.stage_probes[1] if self.stage_probes is not None else None
        if recover:
            from assignment.training.planning.count_probe import CountProbe
            from assignment.training.planning.probe import HoldingProbe
            cp_path = Path(probe_contact) if probe_contact else DEFAULT_CONTACT_PROBE
            kp_path = Path(probe_count) if probe_count else DEFAULT_COUNT_PROBE
            if not cp_path.exists():
                raise FileNotFoundError(f'recover=True requires contact probe at {cp_path}')
            if not kp_path.exists():
                raise FileNotFoundError(f'recover=True requires count probe at {kp_path}')
            self.contact_probe = HoldingProbe(cp_path, device)
            if self.count_probe is None:
                self.count_probe = CountProbe(kp_path, device)

        for pr in (self.hold_probe, self.contact_probe, self.count_probe):
            if pr is not None:
                for p in pr.model.parameters():
                    p.requires_grad_(False)
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = self.score_gap = None
        self.goal_hold_fwd = self.goal_hold_t = self.seg_end = self._fwd_H = None
        self.segments, self.stage_carry = [], []
        self._fwd_raw_h, self._fwd_rising_H, self._fwd_falling_H, self._seg_held = [], False, False, False
        self._rec_C, self._count_hist, self._held_probs, self._held_counts = False, [], [], []
        self._held_steps, self._max_held_steps, self._was_holding = 0, 0, False
        self._k_before_release, self._free_after_hold, self._exhausted_dwell = None, 0, 0
        self._desynced, self._empty_dwell, self._next_seg = False, 0, 1
        self._resume_after, self._retry_cursor, self._seg_retries = None, 0, {}
        self.k_real = 0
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
                gh = (ph >= self.hold_probe.threshold).tolist()
                self.goal_hold_fwd = gh
                self.goal_hold_t = torch.tensor(gh, device=self.goals.device, dtype=torch.float32)
                self.seg_end = _segment_ends(gh)
                self.segments = self._build_segments(gh)
                self.stage_carry = [c0 for _, c0, _, _ in self.segments]

    # ---- failure recovery ---------------------------------------------------------------------

    def _build_segments(self, gh):
        """Decompose subgoals into per-box segments [(pre_grasp, carry_start, carry_end, post_place)]."""
        last = len(gh) - 1
        stretches = []
        j = 0
        while j < len(gh):
            if gh[j]:
                j0 = j
                while j + 1 < len(gh) and gh[j + 1]:
                    j += 1
                stretches.append((j0, j))
            j += 1
        if not stretches:
            return []
        if len(stretches) != 4 and self.count_probe is not None:
            by_k = {}
            for j0, j1 in stretches:
                k = int(self.count_probe.probs(self.goals[j0:j1 + 1]).mean(0).argmax())
                if k not in by_k or j0 > by_k.get(k - 1, (j0,))[0]:
                    by_k[k] = (j0, j1)
            picked = []
            for k in range(4):
                cand = by_k.get(k, stretches[min(k, len(stretches) - 1)])
                if picked and cand[0] <= picked[-1][0]:
                    cand = next((s for s in stretches if s[0] > picked[-1][0]), picked[-1])
                if not picked or cand[0] > picked[-1][0]:
                    picked.append(cand)
            stretches = picked
        return [(max(0, j0 - 1), j0, j1, min(j1 + 1, last)) for j0, j1 in stretches]

    def _segment_of(self, m):
        """Segment index s in 0..len(segments)-1 containing subgoal m."""
        for s, (_, _, _, end) in enumerate(self.segments):
            if m <= end:
                return s
        return max(0, len(self.segments) - 1)

    def _next_box_pre_grasp(self):
        """Pre-grasp subgoal of the next unvisited box spot (cycling across spots if all were tried)."""
        n = len(self.segments)
        if self._next_seg < n:
            s = self._next_seg
            self._next_seg += 1
            return self.segments[s][0]
        cur_s = self._segment_of(self.index)
        for _ in range(n):
            s = self._retry_cursor % n
            self._retry_cursor += 1
            if s != cur_s or n == 1:
                return self.segments[s][0]
        return self.segments[0][0]

    def _event(self, kind, frm, to, **extra):
        self.goal_events.append({'step': self.calls*STRIDE, 'type': kind, 'from': frm, 'to': to, **extra})
        self.last_event[kind] = self.calls

    def _recover_step(self, z):
        """Closed-loop slip/stall detection and subgoal switching on real latent z."""
        p_h = float(self.hold_probe.prob(z[None, None])[0])
        p_c = float(self.contact_probe.prob(z[None, None])[0])
        C = self._rec_C = (p_c >= self.contact_probe.threshold)
        cp = self.count_probe.probs(z[None])[0]
        H = bool(self._fwd_H)
        gh = self.goal_hold_fwd

        if H:
            if self._fwd_rising_H:
                self._max_held_steps = 0
            self._count_hist = []
            self._held_probs = (self._held_probs + [cp])[-3:]
            k_now = self.k_real = int(torch.stack(self._held_probs).mean(0).argmax())
            self._held_counts.append(k_now)
            self._held_steps += 1
            self._max_held_steps = max(self._max_held_steps, self._held_steps)
            self._was_holding = True
            self._free_after_hold = 0
            self._empty_dwell = 0
            self._exhausted_dwell = 0

            self.goal_index(z)
            if self.segments:
                s_cur = self._segment_of(self.index)
                self._next_seg = max(self._next_seg, s_cur + 1)
                # Once steadily lifted for 3 agent frames (15 env steps), align tower height if desynced
                if self._desynced and self._held_steps >= 3:
                    self._desynced = False
                    k_idx = min(max(k_now, 0), len(self.segments) - 1)
                    if k_idx != s_cur:
                        _, c0, c1, _ = self.segments[k_idx]
                        target_m = c0 + 1 if (c1 - c0) >= 2 else c1
                        old_m = self.index
                        self._resume_after = ((k_idx, max(self._next_seg, k_idx + 1))
                                              if k_idx < s_cur else None)
                        self.index = target_m
                        self._seg_held = True
                        self.exhausted = False
                        self._event('recover_sync', old_m, target_m, stage=k_now, from_seg=s_cur)
        else:
            self._held_probs = []
            self._count_hist = (self._count_hist + [cp])[-3:]
            k_now = self.k_real = int(torch.stack(self._count_hist).mean(0).argmax())

            if self._fwd_falling_H:
                hc = self._held_counts[:-1] if len(self._held_counts) >= 3 else self._held_counts
                self._k_before_release = int(np.median(hc)) if hc else k_now
                self._free_after_hold = 0
            self._held_counts = []
            self._held_steps = 0

            prev_m = self.index
            self.goal_index(z)
            if self.segments:
                s_cur = self._segment_of(self.index)
                if gh is not None and not gh[self.index] and self.index >= self.segments[s_cur][0]:
                    # Redirect past already-consumed box spots once retracted out of synced layer k_sync
                    if (self._resume_after is not None
                            and s_cur > self._resume_after[0]
                            and s_cur < self._resume_after[1]
                            and self._resume_after[1] < len(self.segments)):
                        r_seg = self._resume_after[1]
                        target_m = self.segments[r_seg][0]
                        old_m = self.index
                        self._next_seg = max(self._next_seg, r_seg + 1)
                        self._resume_after = None
                        self._set_index_fwd(target_m)
                        self._empty_dwell = 0
                        self._event('recover_sync', old_m, target_m, stage=k_now, reason='resume')
                    elif self._resume_after is None:
                        self._next_seg = max(self._next_seg, s_cur + 1)

                if self.exhausted:
                    # Keep 16-candidate guided stabilization at g_last while a 4th box settles;
                    # only recycle to another box if the episode is still running after settle
                    self.exhausted = False
                    self._exhausted_dwell = 0 if C else (self._exhausted_dwell + 1)
                elif self._exhausted_dwell > 0:
                    if C or self.index < len(self.goals) - 1:
                        self._exhausted_dwell = 0
                    else:
                        self._exhausted_dwell += 1
                if self._exhausted_dwell >= self.recover_settle_steps:
                    self._exhausted_dwell = 0
                    self._desynced = True
                    self._resume_after = None
                    old_m = self.index
                    target_m = self._next_box_pre_grasp()
                    self.index = target_m
                    self._seg_held = False
                    self._empty_dwell = 0
                    self._event('recover_grasp', old_m, target_m, reason='exhausted', stage=k_now)

                # Confirmed mid-way / grasp drop check while stuck on a carry subgoal:
                # wait until BOTH not H and not C hold for recover_settle_steps (50 env steps)
                if self._was_holding:
                    self._free_after_hold = 0 if C else (self._free_after_hold + 1)
                    if self._free_after_hold >= self.recover_settle_steps:
                        held_dur = self._max_held_steps
                        self._was_holding = False
                        self._max_held_steps = 0
                        self._free_after_hold = 0
                        k_prev = self._k_before_release if self._k_before_release is not None else k_now
                        placed_ok = (k_prev < 3) and (k_now > k_prev)
                        if not placed_ok and gh is not None and gh[self.index]:
                            old_m = self.index
                            pre_s, c0, _, _ = self.segments[s_cur]
                            # Brief slip right at lift: re-grasp the same box once before skipping it
                            if held_dur <= 8 and old_m == c0 and pre_s < c0 and self._seg_retries.get(s_cur, 0) < 1:
                                self._seg_retries[s_cur] = self._seg_retries.get(s_cur, 0) + 1
                                target_m = pre_s
                                reason = 'slip_retry'
                            else:
                                self._desynced = True
                                self._resume_after = None
                                target_m = self._next_box_pre_grasp()
                                reason = 'drop'
                            self.index = target_m
                            self._seg_held = False
                            self._empty_dwell = 0
                            self._event('recover_grasp', old_m, target_m,
                                        reason=reason, stage=k_now, prev_stage=k_prev)

                # Empty-hand stall check (never interrupts active grasp contact C or settling 4th box)
                if C or self.exhausted or self.index != prev_m:
                    self._empty_dwell = 0
                else:
                    self._empty_dwell += 1
                    if self._empty_dwell >= self.recover_stall_steps:
                        self._desynced = True
                        self._resume_after = None
                        old_m = self.index
                        target_m = self._next_box_pre_grasp()
                        self.index = target_m
                        self._seg_held = False
                        self._empty_dwell = 0
                        self._event('recover_grasp', old_m, target_m, reason='stall', stage=k_now)

        self.recover_trace.append([self.calls*STRIDE, self.index, self.mode,
                                   int(H), int(C), k_now, round(p_h, 3), round(p_c, 3)])

    # ---- goal index ---------------------------------------------------------------------------

    def _hold_prob(self, z):
        """Holding probability for raw latents z (..., d)."""
        hp = self.hold_probe
        return torch.sigmoid(hp.model((z - hp.mean) / hp.std)).squeeze(-1)

    def _update_fwd_hold(self, z):
        """Update debounced holding state _fwd_H from hold_probe."""
        if self.hold_probe is None or z.numel() != len(self.hold_probe.mean):
            self._fwd_rising_H = False
            self._fwd_falling_H = False
            return
        prev = self._fwd_H
        raw = bool(self.hold_probe.prob(z[None, None])[0] >= self.hold_probe.threshold)
        hist = self._fwd_raw_h = (self._fwd_raw_h + [raw])[-2:]
        if self._fwd_H is None:
            self._fwd_H = raw
        elif len(hist) == 2 and hist[0] == hist[1] != self._fwd_H:
            self._fwd_H = hist[1]
        self._fwd_rising_H = bool(self._fwd_H and prev is not None and not prev)
        self._fwd_falling_H = bool(not self._fwd_H and prev)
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
        return self._choose(blocks, pred), self.mode

    def _choose(self, blocks, pred):
        """Best of the candidate chunks (n, generate, action_dim) given their rollouts (or None)."""
        if pred is not None:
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
    def step(self, frame):
        """Three phases, also driven separately by the batched evaluator (vec.py), which encodes many
        agents' frames and plans their chunks in shared batches:
          observe(z) -> whether a new chunk is needed; _plan() -> (chunk, mode); act(chunk, mode)."""
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        if self.observe(self._encode(frame[None])[0]):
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
    def observe(self, z):
        """Update the episode state with the latent z of the current frame. Returns True when the
        action queue is empty, i.e. a chunk must be planned before act()."""
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.last_z = z  # raw latent of this frame, for data logging
        self._advances, self._z = [], z
        if self.hold_probe is not None:
            self._update_fwd_hold(z)
        if self.recover:
            self._recover_step(z)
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
