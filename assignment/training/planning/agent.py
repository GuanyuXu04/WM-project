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
#   guided       : 16-candidate world-model planning towards the active subgoal g_m
#   policy_place : (-recover) 16-candidate world-model-screened policy placement from carry_end
#   exhausted    : (-recover) all scripted box spots visited -> 16-candidate policy for loose boxes
MODES = ('guided', 'policy_place', 'exhausted')
POLICY_MODES = ('policy_place', 'exhausted')

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HOLDING_PROBE = PROJECT_ROOT / 'checkpoints/probe/holding-mlp-c1.pt'
DEFAULT_CONTACT_PROBE = PROJECT_ROOT / 'checkpoints/probe/contact-mlp-c1.pt'
DEFAULT_COUNT_PROBE = PROJECT_ROOT / 'checkpoints/probe/count5-mlp-c1.pt'
FALLBACK_COUNT_PROBE = PROJECT_ROOT / 'checkpoints/probe/count-mlp-c1.pt'
DEFAULT_RRST_UPDATER = PROJECT_ROOT / 'checkpoints/rrst/updater/model.pt'
DEFAULT_RRST_DECODER = PROJECT_ROOT / 'checkpoints/rrst/decoder/model.pt'


def _segment_ends(goal_hold, include_post=True):
    """For each subgoal m, the last subgoal index belonging to the current box's segment.

    With include_post=True (default goal-fwd), a box's segment runs through its contiguous held
    stretch (goal_hold == True) plus the first release/post-place frame right after that stretch.
    With include_post=False (recover=True), guided planning stops at carry_end so cautious placement
    between carry_end and post_place is handled by 16-candidate policy_place without premature release.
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
            ends[m] = min(j_end + (1 if include_post else 0), n - 1)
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

    Closed-loop slip/stall recovery + cautious 16-candidate placement (recover=True):
      * Each untouched box segment uses unmodified forward-scoring subgoals [pre_s .. carry_end_s]
        to grasp, lift, and transport the box over the tower. If a slip, drop, or stall occurs on
        the active box, only that box's remaining subgoals are abandoned (_desynced=True) while
        all subsequent untouched box segments remain active up to their carry_end.
      * Between carry_end and the next box's pre_grasp (regardless of whether an earlier failure
        occurred), 'policy_place' takes over with 16-candidate world-model rollouts scored by
        sustained stack-count gain + anti-collapse/anti-drop penalties, advancing once settled
        (with anti-deadlock guards on hover stall and post-release contact sticking).
      * Once all 4 scripted box segments are visited, 'exhausted' uses 16-candidate world-model
        rollouts to grasp loose boxes safely without hitting the tower and stack them.
    """

    scoring = 'endpoint'
    hold_probe = None
    contact_probe = None
    count_probe = None
    fwd_horizon_start, fwd_bonus, fwd_hold_weight = 2, 0.05, 1.5
    act_perp_clip, act_prog_cap = 0.75, 0.35
    recover = False
    rrst = False
    rrst_net = None
    rrst_dec = None
    rrst_alpha = 1.0
    recover_settle_steps, recover_stall_steps, recover_place_steps, recover_max_slips = 10, 80, 60, 2

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, scoring='endpoint',
                 recover=False, rrst=False, rrst_updater=None, rrst_decoder=None, rrst_alpha=1.0,
                 probe_holding=None, probe_contact=None,
                 stage_drop=0., stage_gain=0., stage_gamma=1., probe_count=None,
                 fwd_horizon_start=2, fwd_bonus=0.05, fwd_hold_weight=1.5,
                 act_perp_clip=0.75, act_prog_cap=0.35,
                 recover_settle_steps=10, recover_stall_steps=80, recover_place_steps=60,
                 recover_max_slips=2, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.scoring = 'forward' if rrst else scoring
        self.fwd_horizon_start, self.fwd_bonus, self.fwd_hold_weight = fwd_horizon_start, fwd_bonus, fwd_hold_weight
        self.act_perp_clip, self.act_prog_cap = act_perp_clip, act_prog_cap
        self.recover = recover
        self.rrst = bool(rrst)
        self.rrst_alpha = float(rrst_alpha)
        self.recover_settle_steps = recover_settle_steps
        self.recover_stall_steps = recover_stall_steps
        self.recover_place_steps = recover_place_steps
        self.recover_max_slips = recover_max_slips
        # Stage-aware selection (see _stage_terms). probe_count alone (weights 0) only logs unless recover=True.
        self.stage_drop, self.stage_gain, self.stage_gamma = stage_drop, stage_gain, stage_gamma
        self.stage_probes = None
        if stage_drop or stage_gain:
            from assignment.training.planning.count_probe import CountProbe
            from assignment.training.planning.probe import HoldingProbe
            if not (probe_holding and probe_count):
                raise ValueError('stage_drop / stage_gain need probe_count and probe_holding')
            self.stage_probes = (HoldingProbe(probe_holding, device), CountProbe(probe_count, device))
        elif probe_count and not (recover or rrst):
            from assignment.training.planning.count_probe import CountProbe
            from assignment.training.planning.probe import HoldingProbe
            if not probe_holding:
                raise ValueError('stage scoring needs probe_holding and probe_count')
            self.stage_probes = (HoldingProbe(probe_holding, device), CountProbe(probe_count, device))

        self.hold_probe = self.stage_probes[0] if self.stage_probes is not None else None
        if self.hold_probe is None and (self.scoring in ('forward', 'action') or recover or rrst):
            hp_path = Path(probe_holding) if probe_holding else DEFAULT_HOLDING_PROBE
            if (recover or rrst) and not hp_path.exists():
                raise FileNotFoundError(f'holding probe required at {hp_path}')
            if hp_path.exists():
                from assignment.training.planning.probe import HoldingProbe
                self.hold_probe = HoldingProbe(hp_path, device)

        self.contact_probe = None
        self.count_probe = self.stage_probes[1] if self.stage_probes is not None else None
        if recover or rrst:
            from assignment.training.planning.count_probe import CountProbe
            from assignment.training.planning.probe import HoldingProbe
            cp_path = Path(probe_contact) if probe_contact else DEFAULT_CONTACT_PROBE
            if probe_count:
                kp_path = Path(probe_count)
            else:
                kp_path = DEFAULT_COUNT_PROBE if DEFAULT_COUNT_PROBE.exists() else FALLBACK_COUNT_PROBE
            if not cp_path.exists():
                raise FileNotFoundError(f'contact probe required at {cp_path}')
            if not kp_path.exists():
                raise FileNotFoundError(f'count probe required at {kp_path}')
            self.contact_probe = HoldingProbe(cp_path, device)
            if self.count_probe is None:
                self.count_probe = CountProbe(kp_path, device)

        self.rrst_net = None
        self.rrst_dec = None
        if rrst:
            from assignment.training.planning.rrst_model import load_rrst_decoder, load_rrst_updater
            up_path = Path(rrst_updater) if rrst_updater else DEFAULT_RRST_UPDATER
            if not up_path.exists():
                raise FileNotFoundError(f'rrst=True requires trained RRST updater at {up_path}')
            self.rrst_net, _ = load_rrst_updater(up_path, device)
            dec_path = Path(rrst_decoder) if rrst_decoder else DEFAULT_RRST_DECODER
            if dec_path and dec_path.exists():
                self.rrst_dec, _ = load_rrst_decoder(dec_path, device)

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
        self.last_distance = self.goals = self.gap = self.score_gap = self.goal_delta = self.goal_dir = None
        self.goal_hold_fwd = self.goal_hold_t = self.seg_end = self._fwd_H = None
        self.segments, self.stage_carry = [], []
        self._fwd_raw_h, self._fwd_rising_H, self._fwd_falling_H, self._seg_held = [], False, False, False
        self._raw_c, self._rec_C = [], None
        self._count_hist, self._held_probs, self._held_counts = [], [], []
        self._held_steps, self._was_holding = 0, False
        self._k_before_release, self._k_before_place = None, None
        self._free_after_hold, self._guided_unheld_steps, self._exhausted_dwell = 0, 0, 0
        self._pp_steps, self._pp_unheld_steps = 0, 0
        self._carry_dwell, self._c1_best_ratio, self._c1_no_improve = 0, float('inf'), 0
        self._desynced, self._empty_dwell, self._next_seg = False, 0, 1
        self._grasp_seg, self._contact_run, self._post_contact_free, self._grasp_slips = 0, 0, 0, 0
        self.k_real = 0
        self.exhausted, self.calls, self.trace = False, 0, []
        self.goal_events, self.mode, self._plan_mode = [], 'guided', 'guided'
        self.reach_trace, self._z, self._advances = [], None, []
        self.recover_trace, self.last_event, self.select_trace = [], {}, []
        self._z_init = self.goals_nom = self.gap_nom = self._med_gap_nom = None
        self.rrst_layout = self._rrst_stage_id = self._rrst_role_id = self._rrst_rel_pos = None
        self._rrst_h = None
        self._pred_queue = []
        self._rrst_k_tower, self._rrst_k_before_hold, self._rrst_unheld_run = 0, 0, 0
        self._rrst_free_counts, self._rrst_carry_dwell, self.rrst_shift_ratio = [], 0, 0.0
        self._rrst_last_sync_call = -100
        self.rrst_trace = []
        self.oracle_trace = []
        if goal_frames is not None:
            self._z_init = self._encode(np.asarray(init_frame)[None])[0]
            self.goals_nom = self._encode(np.asarray(goal_frames))
            self.goals = self.goals_nom.clone()
            prev = torch.cat([self._z_init[None], self.goals[:-1]])
            delta = self.goals - prev
            self.goal_delta = delta
            self.gap_nom = delta.square().sum(-1)
            self._med_gap_nom = self.gap_nom.median().clamp(min=1e-6)
            self.gap = self.gap_nom.clone()
            self.goal_dir = delta / self.gap.clamp(min=1e-12).sqrt().unsqueeze(-1)
            self.score_gap = self.gap.clamp(min=0.25*self._med_gap_nom)
            if self.hold_probe is not None and self.goals.size(-1) == len(self.hold_probe.mean):
                ph = self.hold_probe.prob(self.goals[:, None])
                gh = (ph >= self.hold_probe.threshold).tolist()
                self.goal_hold_fwd = gh
                self.goal_hold_t = torch.tensor(gh, device=self.goals.device, dtype=torch.float32)
                self.seg_end = _segment_ends(gh, include_post=not self.recover)
                self.segments = self._build_segments(gh)
                self.stage_carry = [c0 for _, c0, _, _ in self.segments]
                if self.rrst:
                    from assignment.training.planning.rrst_model import decompose_subgoals
                    cp_nom = self.count_probe.probs(self.goals_nom).cpu().numpy() if self.count_probe is not None else None
                    self.rrst_layout = decompose_subgoals(gh, cp_nom)
                    self._rrst_stage_id = torch.from_numpy(self.rrst_layout.stage_id).to(self.goals.device)
                    self._rrst_role_id = torch.from_numpy(self.rrst_layout.role_id).to(self.goals.device)
                    self._rrst_rel_pos = torch.from_numpy(self.rrst_layout.rel_pos).to(self.goals.device)
                    self._rrst_h = self.rrst_net.init_hidden(1, self.goals.device)

    def _recompute_goal_geometry(self):
        """Refresh delta/gap/score_gap after online RRST subgoal modification, floored by nominal median gap."""
        prev = torch.cat([self._z_init[None], self.goals[:-1]])
        delta = self.goals - prev
        self.goal_delta = delta
        min_gap = 0.25 * self._med_gap_nom
        self.gap = delta.square().sum(-1).clamp(min=0.5 * self.gap_nom, max=2.5 * self.gap_nom).clamp(min=min_gap)
        self.score_gap = self.gap
        self.goal_dir = delta / self.gap.sqrt().unsqueeze(-1)

    @torch.no_grad()
    def oracle_update(self, res, z_star, apply=True, sync_index=True):
        """Privileged counterfactual-oracle subgoals (evaluate.py --oracle-goals; diagnostic only).

        res: OracleWorker.query() result for the current state; z_star: (n, d) latents of its frames, the
        oracle's phase-aligned subgoals for indices res['j'] (stages >= the tower height it starts from).
        Logs, per refreshed subgoal j, |g_j - g*_j|^2 / gap0_j for the current subgoals and for G0 (the RRST
        validation metric; < tau is a hit), and for an RRST agent also the per-dimension MSE in its
        normalised latent space. apply=True replaces those subgoals (a perfect RRST); sync_index=True also
        moves the active subgoal to the oracle's current one, m*."""
        row = dict(step=self.calls*STRIDE, m=int(self.index), ok=bool(res.get('ok')),
                   reason=res.get('reason'), sec=round(float(res.get('seconds', 0.0)), 2))
        if z_star is not None:
            js = torch.as_tensor(res['j'], device=self.goals.device, dtype=torch.long)
            gap = self.gap_nom[js].clamp(min=1e-6)
            d_cur, d_nom = self.goals[js] - z_star, self.goals_nom[js] - z_star
            row.update(k=int(res['k_start']), held=bool(res['held_start']), m_star=int(res['m_star']),
                       oracle_steps=int(res['oracle_steps']), j=res['j'].tolist(),
                       r_cur=[round(float(v), 4) for v in d_cur.square().sum(-1) / gap],
                       r_nom=[round(float(v), 4) for v in d_nom.square().sum(-1) / gap])
            if self.rrst_net is not None:
                inv = 1.0 / self.rrst_net.z_std.clamp(min=1e-6)
                row['mse_cur'] = [round(float(v), 5) for v in (d_cur * inv).square().mean(-1)]
                row['mse_nom'] = [round(float(v), 5) for v in (d_nom * inv).square().mean(-1)]
            if apply:
                self.goals[js] = z_star
                self._recompute_goal_geometry()
                m_star = int(res['m_star'])
                if sync_index and m_star != self.index:
                    old = self.index
                    self.index = m_star
                    self._seg_held = bool(self._fwd_H) or bool(res['held_start'])
                    self._event('oracle_sync', old, m_star, stage=int(res['k_start']))
        self.oracle_trace.append(row)

    def _rrst_step(self, z):
        """Online Recursive Residual Subgoal Transport + bidirectional phase sync after each executed block."""
        from assignment.training.planning.rrst_model import (
            ROLE_CARRY_MID, ROLE_CARRY_START, active_segment_residual, manifold_nominal_residual,
        )
        p_h = float(self.hold_probe.prob(z[None, None])[0])
        p_c = float(self.contact_probe.prob(z[None, None])[0])
        raw_c = bool(p_c >= self.contact_probe.threshold)
        hist_c = self._raw_c = (self._raw_c + [raw_c])[-2:]
        if self._rec_C is None:
            self._rec_C = raw_c
        elif len(hist_c) == 2 and hist_c[0] == hist_c[1] != self._rec_C:
            self._rec_C = hist_c[1]
        C = bool(self._rec_C)
        H = bool(self._fwd_H)
        cp = self.count_probe.probs(z[None])[0]  # (5,)
        probe_t = torch.cat([
            torch.tensor([p_h, p_c], device=z.device, dtype=torch.float32),
            cp.float(),
        ], dim=0)[None]  # (1, 7)

        # Track unoccluded settled tower count when empty-handed
        if not H:
            self._rrst_free_counts = (self._rrst_free_counts + [cp])[-3:]
            k_free = int(torch.stack(self._rrst_free_counts).mean(0).argmax())
            if not C or len(self._rrst_free_counts) >= 2:
                self._rrst_k_tower = k_free
            self.k_real = self._rrst_k_tower
        else:
            self._rrst_free_counts = []
            if self._fwd_rising_H:
                self._rrst_k_before_hold = self._rrst_k_tower
            self.k_real = self._rrst_k_tower

        # 1. Online recursive GRU_theta + Delta_theta subgoal update (warm-start at t=0, transport at t>=1)
        gate_val = 0.0
        if len(self.executed) == 0:
            zero_vec = torch.zeros_like(z)
            _, self._rrst_h = self.rrst_net.forward_gru_sequence(
                z[None, None], self._z_init[None], zero_vec[None, None], zero_vec[None, None],
                probe_t[:, None], self._rrst_h,
            )
        else:
            if self._pred_queue:
                z_wm_pred = self._pred_queue.pop(0)
            else:
                z_wm_pred = z
            e_dyn = z - z_wm_pred
            e_nom = manifold_nominal_residual(z[None], self._z_init[None], self.goals_nom[None])[0]
            m_t = torch.tensor([self.index], device=z.device, dtype=torch.long)
            e_plan = active_segment_residual(z[None], self._z_init[None], self.goals[None], m_t)[0]

            r_seq, self._rrst_h = self.rrst_net.forward_gru_sequence(
                z[None, None], self._z_init[None], e_nom[None, None], e_dyn[None, None],
                probe_t[:, None], self._rrst_h,
            )
            r_t = r_seq[:, 0]
            g_next, _, gate = self.rrst_net.transport_step(
                self.goals_nom[None], self.goals[None], z[None], self._z_init[None],
                r_t, e_plan[None], e_dyn[None], probe_t,
                self._rrst_stage_id[None], self._rrst_role_id[None], self._rrst_rel_pos[None], m_t,
            )
            gate_val = float(gate.item())
            k_active = min(int(self._rrst_k_before_hold if H else self._rrst_k_tower), 3)
            g_cand = self.goals_nom + self.rrst_alpha * (g_next[0] - self.goals_nom)
            upd_mask = (self._rrst_stage_id >= k_active).unsqueeze(-1)
            self.goals = torch.where(upd_mask, g_cand, self.goals)
            self._recompute_goal_geometry()
            self.rrst_shift_ratio = float(
                ((self.goals[self.index] - self.goals_nom[self.index]).square().sum()
                 / self.gap_nom[self.index].clamp(min=1e-6)).sqrt().item()
            )

        # 2. Standard subgoal advancement on updated G^(t)
        prev_m = self.index
        self.goal_index(z)

        # 3. Bidirectional phase sync: slip/drop regression, collapse sync, and smooth carry progression
        lay = self.rrst_layout
        gh = self.goal_hold_fwd
        if H:
            self._rrst_unheld_run = 0
            if self.index != prev_m:
                self._rrst_carry_dwell = 0
            else:
                self._rrst_carry_dwell += 1
            s_cur = int(lay.stage_id[self.index])
            c_end = int(lay.stage_carry_end[s_cur])
            role_cur = int(lay.role_id[self.index])
            if role_cur in (ROLE_CARRY_START, ROLE_CARRY_MID) and self.index < c_end:
                d_cur = float((z - self.goals[self.index]).square().sum())
                d_nxt = float((z - self.goals[self.index + 1]).square().sum())
                if (self._rrst_carry_dwell >= 6 and d_nxt < d_cur) or self._rrst_carry_dwell >= 16:
                    old_m = self.index
                    self._event('skip', old_m, old_m + 1, reason='rrst_carry_progress')
                    self._set_index_fwd(old_m + 1)
                    self._rrst_carry_dwell = 0
        else:
            self._rrst_carry_dwell = 0
            self._rrst_unheld_run += 1
            old_m = self.index
            s_cur = int(lay.stage_id[old_m])
            k_clamped = min(int(self._rrst_k_tower), 3)

            # Subcase A: Stuck on a HOLD subgoal while empty-handed -> verify early placement vs drop/slip regression
            if gh[old_m] and self._rrst_unheld_run >= 4:
                entry_k = int(lay.stage_entry[k_clamped])
                if self._rrst_k_tower > self._rrst_k_before_hold and self._seg_held:
                    nxt_m = min(max(old_m + 1, entry_k), len(self.goals) - 1)
                    if nxt_m != old_m:
                        self._set_index_fwd(nxt_m)
                        self._rrst_last_sync_call = self.calls
                        self._event('rrst_sync', old_m, nxt_m, reason='placed_sync', stage=self._rrst_k_tower)
                        self._rrst_unheld_run = 0
                elif old_m > entry_k:
                    self.index = entry_k
                    self._seg_held = False
                    self._rrst_last_sync_call = self.calls
                    self._event('rrst_regress', old_m, entry_k, reason='drop_or_slip', stage=self._rrst_k_tower)
                    self._rrst_unheld_run = 0

            # Subcase B: Hands-free tower collapse or stage catch-up with cooldown
            elif not C and self._rrst_unheld_run >= 6 and (self.calls - self._rrst_last_sync_call >= 12):
                entry_k = int(lay.stage_entry[k_clamped])
                if k_clamped < s_cur and entry_k < old_m:
                    self.index = entry_k
                    self._seg_held = False
                    self._rrst_last_sync_call = self.calls
                    self._event('rrst_regress', old_m, entry_k, reason='collapse_sync', stage=self._rrst_k_tower)
                    self._rrst_unheld_run = 0
                elif self._rrst_k_tower < 4 and k_clamped > s_cur and old_m < entry_k:
                    self._set_index_fwd(entry_k)
                    self._rrst_last_sync_call = self.calls
                    self._event('rrst_sync', old_m, entry_k, reason='stage_catchup', stage=self._rrst_k_tower)
                    self._rrst_unheld_run = 0

        self.rrst_trace.append([
            self.calls * STRIDE, self.index, int(H), int(C), int(self._rrst_k_tower),
            round(self.rrst_shift_ratio, 3), round(gate_val, 3),
        ])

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

    def _reset_grasp_watch(self, seg):
        self._grasp_seg = seg
        self._contact_run = 0
        self._post_contact_free = 0
        self._grasp_slips = 0
        self._empty_dwell = 0

    def _switch_to_next_box(self, reason, **extra):
        """Advance to the next untouched box's pre_grasp subgoal, or 16-cand policy if all spots were used."""
        old_m = self.index
        s = max(self._next_seg, self._segment_of(old_m) + 1)
        self._carry_dwell = 0
        self._c1_best_ratio = float('inf')
        self._c1_no_improve = 0
        self._pp_steps = 0
        self._pp_unheld_steps = 0
        self._k_before_place = None
        if s < len(self.segments):
            self._next_seg = s + 1
            target_m = self.segments[s][0]
            self.index = target_m
            self._seg_held = False
            self._plan_mode = 'guided'
            self._reset_grasp_watch(s)
            self._event('recover_grasp', old_m, target_m, reason=reason, **extra)
        else:
            self._next_seg = len(self.segments)
            self._plan_mode = 'exhausted'
            self._reset_grasp_watch(self._grasp_seg)
            self._event('recover_grasp', old_m, old_m, reason=f'{reason}_exhausted', **extra)

    def _enter_policy_place(self, k_now, s_cur, reason='policy_place'):
        """Hand placement from carry_end over to 16-candidate world-model-screened policy_place."""
        hc = self._held_counts[:-1] if len(self._held_counts) >= 3 else self._held_counts
        self._k_before_place = int(np.median(hc)) if hc else k_now
        self._plan_mode = 'policy_place'
        self._pp_steps = 0
        self._pp_unheld_steps = 0
        self._free_after_hold = 0
        self._event('recover_sync', self.index, self.index,
                    reason=reason, stage=k_now, from_seg=s_cur)

    def _event(self, kind, frm, to, **extra):
        self.goal_events.append({'step': self.calls*STRIDE, 'type': kind, 'from': frm, 'to': to, **extra})
        self.last_event[kind] = self.calls

    def _recover_step(self, z):
        """Closed-loop slip/stall recovery + carry_end -> 16-candidate cautious placement handoff."""
        p_h = float(self.hold_probe.prob(z[None, None])[0])
        p_c = float(self.contact_probe.prob(z[None, None])[0])
        raw_c = bool(p_c >= self.contact_probe.threshold)
        hist_c = self._raw_c = (self._raw_c + [raw_c])[-2:]
        if self._rec_C is None:
            self._rec_C = raw_c
        elif len(hist_c) == 2 and hist_c[0] == hist_c[1] != self._rec_C:
            self._rec_C = hist_c[1]
        C = bool(self._rec_C)
        cp = self.count_probe.probs(z[None])[0]
        H = bool(self._fwd_H)
        gh = self.goal_hold_fwd
        max_k = self.count_probe.classes - 1
        unheld_limit = max(24, 2 * self.recover_settle_steps)

        # 1. All 4 scripted box spots were already visited: 16-candidate screened policy for loose boxes
        if self._plan_mode == 'exhausted':
            if H:
                self._count_hist = []
                self._held_probs = (self._held_probs + [cp])[-3:]
                k_now = self.k_real = int(torch.stack(self._held_probs).mean(0).argmax())
            else:
                self._held_probs = []
                self._count_hist = (self._count_hist + [cp])[-3:]
                k_now = self.k_real = int(torch.stack(self._count_hist).mean(0).argmax())
            self.recover_trace.append([self.calls*STRIDE, self.index, self._plan_mode,
                                       int(H), int(C), k_now, round(p_h, 3), round(p_c, 3)])
            return

        # 2. Cautious 16-candidate policy placement mode (between carry_end and next box's pre_grasp)
        if self._plan_mode == 'policy_place':
            self._pp_steps += 1
            if H:
                self._count_hist = []
                self._held_probs = (self._held_probs + [cp])[-3:]
                k_now = self.k_real = int(torch.stack(self._held_probs).mean(0).argmax())
                self._held_counts.append(k_now)
                self._free_after_hold = 0
                self._pp_unheld_steps = 0
                if self._k_before_place is None:
                    self._k_before_place = k_now
                # Anti-deadlock guard: prevent indefinite mid-air hover with H=True
                if self._pp_steps >= self.recover_place_steps:
                    self._was_holding = False
                    self._held_counts = []
                    self._held_steps = 0
                    self._desynced = True
                    self._switch_to_next_box('policy_place_timeout', stage=k_now)
            else:
                if self._fwd_falling_H and self._k_before_place is None and self._held_counts:
                    hc = self._held_counts[:-1] if len(self._held_counts) >= 3 else self._held_counts
                    self._k_before_place = int(np.median(hc))
                self._held_probs = []
                self._held_counts = []
                self._held_steps = 0
                self._count_hist = (self._count_hist + [cp])[-3:]
                k_now = self.k_real = int(torch.stack(self._count_hist).mean(0).argmax())
                self._pp_unheld_steps += 1
                self._free_after_hold = 0 if C else (self._free_after_hold + 1)
                # Exit once settled hands-free, or via anti-deadlock guards (C=True sticking / timeout)
                if (self._free_after_hold >= self.recover_settle_steps
                        or self._pp_unheld_steps >= unheld_limit
                        or self._pp_steps >= self.recover_place_steps):
                    self._was_holding = False
                    self._free_after_hold = 0
                    self._pp_unheld_steps = 0
                    k_prev = self._k_before_place if self._k_before_place is not None else k_now
                    placed_ok = (k_prev < max_k) and (k_now > k_prev)
                    if not placed_ok:
                        self._desynced = True
                    self._switch_to_next_box('after_policy_place' if placed_ok else 'policy_place_drop',
                                             stage=k_now, prev_stage=k_prev)
            self.recover_trace.append([self.calls*STRIDE, self.index, self._plan_mode,
                                       int(H), int(C), k_now, round(p_h, 3), round(p_c, 3)])
            return

        # 3. Subgoal-guided mode ('guided': grasp & carry up to carry_end)
        if H:
            self._count_hist = []
            self._held_probs = (self._held_probs + [cp])[-3:]
            k_now = self.k_real = int(torch.stack(self._held_probs).mean(0).argmax())
            self._held_counts.append(k_now)
            self._held_steps += 1
            self._was_holding = True
            self._free_after_hold = 0
            self._guided_unheld_steps = 0
            self._exhausted_dwell = 0
            self._reset_grasp_watch(self._grasp_seg)

            prev_m = self.index
            self.goal_index(z)
            if self.index != prev_m:
                self._carry_dwell = 0
                self._c1_best_ratio = float('inf')
                self._c1_no_improve = 0
            else:
                self._carry_dwell += 1

            if self.segments:
                s_cur = self._segment_of(self.index)
                _, c0_cur, c1_cur, _ = self.segments[s_cur]
                self._next_seg = max(self._next_seg, s_cur + 1)
                # Keep intermediate carry progression moving even if tower offset keeps ratio >= tau
                if c0_cur <= self.index < c1_cur:
                    m = self.index
                    d_cur = float((z - self.goals[m]).square().sum())
                    d_nxt = float((z - self.goals[m + 1]).square().sum())
                    if (self._carry_dwell >= 6 and d_nxt < d_cur) or self._carry_dwell >= 16:
                        self._event('skip', m, m + 1, reason='carry_progress')
                        self._set_index_fwd(m + 1)
                        self._carry_dwell = 0
                        self._c1_best_ratio = float('inf')
                        self._c1_no_improve = 0
                # Once carry_end has brought the box over the tower, hand placement over to policy_place
                if self.index >= c1_cur and self._held_steps >= 2:
                    r_c1 = float((z - self.goals[c1_cur]).square().sum() / self.gap[c1_cur])
                    if r_c1 < self._c1_best_ratio * 0.98:
                        self._c1_best_ratio = r_c1
                        self._c1_no_improve = 0
                    else:
                        self._c1_no_improve += 1
                    if (r_c1 < self.tau
                            or (self._carry_dwell >= 8 and self._c1_no_improve >= 3)
                            or self._carry_dwell >= 16):
                        self._enter_policy_place(k_now, s_cur)
        else:
            self._held_probs = []
            self._count_hist = (self._count_hist + [cp])[-3:]
            k_now = self.k_real = int(torch.stack(self._count_hist).mean(0).argmax())

            if self._fwd_falling_H:
                hc = self._held_counts[:-1] if len(self._held_counts) >= 3 else self._held_counts
                self._k_before_release = int(np.median(hc)) if hc else k_now
                self._free_after_hold = 0
                self._guided_unheld_steps = 0
            self._held_counts = []
            self._held_steps = 0
            self._carry_dwell = 0
            self._c1_best_ratio = float('inf')
            self._c1_no_improve = 0

            prev_m = self.index
            self.goal_index(z)
            if self.segments:
                s_cur = self._segment_of(self.index)
                if gh is not None and not gh[self.index] and self.index >= self.segments[s_cur][0]:
                    self._next_seg = max(self._next_seg, s_cur + 1)
                if s_cur != self._grasp_seg:
                    self._reset_grasp_watch(s_cur)

                if self.exhausted:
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
                    self._switch_to_next_box('exhausted', stage=k_now)

                # Condition 1: Box was lifted (H=True), then lost during lift/transport before policy_place
                if self._plan_mode == 'guided' and self._was_holding:
                    self._guided_unheld_steps += 1
                    self._free_after_hold = 0 if C else (self._free_after_hold + 1)
                    if (self._free_after_hold >= self.recover_settle_steps
                            or self._guided_unheld_steps >= unheld_limit):
                        self._was_holding = False
                        self._free_after_hold = 0
                        self._guided_unheld_steps = 0
                        k_prev = self._k_before_release if self._k_before_release is not None else k_now
                        placed_ok = (k_prev < max_k) and (k_now > k_prev)
                        if not placed_ok:
                            self._desynced = True
                            self._switch_to_next_box('drop', stage=k_now, prev_stage=k_prev)
                        else:
                            self._switch_to_next_box('placed_early', stage=k_now, prev_stage=k_prev)

                # Condition 2: Repeated grasp-contact slips on the table without achieving lift
                if self._plan_mode == 'guided' and not self._was_holding:
                    if C:
                        self._contact_run += 1
                        self._post_contact_free = 0
                    elif self._contact_run >= 2:
                        self._post_contact_free += 1
                        if self._post_contact_free >= 6:
                            self._contact_run = 0
                            self._post_contact_free = 0
                            self._grasp_slips += 1
                            if self._grasp_slips >= self.recover_max_slips:
                                self._desynced = True
                                self._switch_to_next_box('grasp_slip', stage=k_now)
                    else:
                        self._contact_run = 0
                        self._post_contact_free = 0

                # Condition 3: Empty-hand stall without progress
                if self._plan_mode == 'guided':
                    if C or self._exhausted_dwell > 0 or self.index != prev_m:
                        self._empty_dwell = 0
                    else:
                        self._empty_dwell += 1
                        if self._empty_dwell >= self.recover_stall_steps:
                            self._desynced = True
                            self._switch_to_next_box('stall', stage=k_now)

        self.recover_trace.append([self.calls*STRIDE, self.index, self._plan_mode,
                                   int(H), int(C), k_now, round(p_h, 3), round(p_c, 3)])

    # ---- goal index ---------------------------------------------------------------------------

    def _hold_prob(self, z):
        """Holding probability for raw latents z (..., d)."""
        hp = self.hold_probe
        return torch.sigmoid(hp.model((z - hp.mean) / hp.std)).squeeze(-1)

    def _contact_prob(self, z):
        """Multi-finger contact probability for raw latents z (..., d)."""
        cp = self.contact_probe
        return torch.sigmoid(cp.model((z - cp.mean) / cp.std)).squeeze(-1)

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
        if self.scoring in ('forward', 'action') and self.goal_hold_fwd is not None:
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
        if self.scoring in ('forward', 'action'):
            idx = self._forward_window()
            h0 = min(self.fwd_horizon_start, pred.size(1) - 1)
            pred_h = pred[:, h0:]
            gap = self.score_gap[idx] if self.score_gap is not None else self.gap[idx]
            goals_w = self.goals[idx]
            d = (pred_h[:, :, None] - goals_w[None, None]).square().sum(-1) / gap
            if self.scoring == 'action' and self.act_perp_clip > 0:
                u = self.goal_dir[idx]  # (W, d)
                e0 = self._z[None] - goals_w  # (W, d)
                e0_perp = e0 - (e0 * u).sum(-1, keepdim=True) * u  # (W, d)
                e0_perp_norm = e0_perp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                clip_scale = (self.act_perp_clip * gap.sqrt().unsqueeze(-1) / e0_perp_norm).clamp(max=1.0)
                # Excess transverse offset beyond clean curvature radius (on current interval j == m):
                # subtracting 2 <dz_perp, beta_perp> removes clutter steering bias without altering baseline ||z_t - g_j||^2.
                cur_mask = (idx == self.index).unsqueeze(-1)
                beta_perp = torch.where(cur_mask, e0_perp * (1.0 - clip_scale), torch.zeros_like(e0_perp))
                dz = pred_h - self._z[None, None]  # (n, H_slice, d)
                dz_perp = dz[:, :, None] - (dz[:, :, None] * u[None, None]).sum(-1, keepdim=True) * u[None, None]
                d = d - 2.0 * (dz_perp * beta_perp[None, None]).sum(-1) / gap
            use_hold = self.hold_probe is not None and self.goal_hold_t is not None and bool(self.fwd_hold_weight)
            if use_hold:
                p_h = self._hold_prob(pred_h)  # (n, H_slice)
                gh_w = self.goal_hold_t[idx]
                if self.scoring == 'action':
                    nxt = (idx + 1).clamp(max=len(self.goal_hold_t) - 1)
                    sust = (gh_w > 0.5) & ((idx > self.index) | (self.goal_hold_t[nxt] > 0.5))
                    p_h_sust = p_h.flip(1).cummin(1).values.flip(1)
                    p_eff = torch.where(sust[None, None], p_h_sust[:, :, None], p_h[:, :, None])
                    d = d + self.fwd_hold_weight * (p_eff - gh_w[None, None]).square()
                else:
                    d = d + self.fwd_hold_weight * (p_h[:, :, None] - gh_w[None, None]).square()
            if self.scoring == 'action' and self.act_prog_cap > 0 and len(idx) > 1 and use_hold:
                gh0, gh1 = bool(self.goal_hold_t[idx[0]] > 0.5), bool(self.goal_hold_t[idx[1]] > 0.5)
                if gh0 != gh1:
                    p_h0 = self._hold_prob(self._z[None])[0]
                    v0 = (self._z[None] - goals_w).square().sum(-1) / gap
                    v0 = v0 + self.fwd_hold_weight * (p_h0 - self.goal_hold_t[idx]).square()
                    r_m = (self._z - self.goals[self.index]).square().sum() / self.gap[self.index].clamp(min=1e-12)
                    tau_gate = 0.08 if gh0 else max(self.tau, 1e-6)
                    psi = (1.0 - r_m / tau_gate).clamp(0.0, 1.0)
                    d = d - psi * v0.clamp(max=self.act_prog_cap)[None, None]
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

    def _score_policy(self, pred):
        """16-candidate world-model cost (lower is better) for policy_place and exhausted modes."""
        n, h_len, _ = pred.shape
        c_probs = self.count_probe.probs(pred)  # (n, H, C)
        ek = (c_probs * self.count_probe.levels).sum(-1)  # (n, H)
        ek0 = self.count_probe.expected(self._z[None]).expand(n, 1)  # (n, 1)
        K = torch.cat([ek0, ek], dim=1)  # (n, H+1)
        k_run_max = K.cummax(1).values
        k_fut_max = K.flip(1).cummax(1).values.flip(1)
        collapse_dd = (k_run_max - k_fut_max)[:, 1:].clamp(min=0).amax(1)  # (n,)

        p_h = self._hold_prob(pred)  # (n, H)
        p_c = self._contact_prob(pred) if self.contact_probe is not None else torch.zeros_like(p_h)
        max_k = self.count_probe.classes - 1

        if bool(self._fwd_H):
            p_h0 = self._hold_prob(self._z[None]).expand(n, 1)
            S = torch.cat([2 * ek0 + p_h0, 2 * ek + p_h], dim=1)  # (n, H+1)
            s_run_max = S.cummax(1).values
            s_fut_max = S.flip(1).cummax(1).values.flip(1)
            s_fut_min = S.flip(1).cummin(1).values.flip(1)
            w_dd = (0.92 ** torch.arange(h_len, device=pred.device, dtype=pred.dtype))[None, :]
            stage_dd = ((s_run_max - s_fut_max)[:, 1:].clamp(min=0) * w_dd).amax(1)
            sustained_gain = (s_fut_min[:, 1:].amax(1) - S[:, 0]).clamp(min=0)

            k_base = (self._k_before_place
                      if (self._plan_mode == 'policy_place' and self._k_before_place is not None)
                      else self.k_real)
            k_target = min(int(k_base) + 1, max_k)
            p_up = c_probs[:, :, k_target:].sum(-1)  # (n, H): P(count >= k_target)
            p_up_sustained = p_up.flip(1).cummin(1).values.flip(1)
            early_stable_place = p_up_sustained.mean(1)
            tail_up = p_up[:, -min(4, h_len):].mean(1)
            return (4.0 * collapse_dd + 2.0 * stage_dd
                    - 2.5 * sustained_gain - 1.5 * early_stable_place - 0.25 * tail_up)

        # Post-release settle in policy_place or completed 4-box stack: retract fingers cleanly
        if self._plan_mode == 'policy_place' or self.k_real >= max_k:
            tail_ek = ek[:, -min(4, h_len):].mean(1)
            return 4.0 * collapse_dd - 1.5 * tail_ek + 1.0 * p_c.mean(1) + 1.0 * p_h.mean(1)

        # Empty-hand exhausted (< max_k boxes): protect existing tower + grasp loose box earliest
        p_h_sustained = p_h.flip(1).cummin(1).values.flip(1)
        return 4.0 * collapse_dd - 2.0 * p_h_sustained.mean(1) - 0.5 * p_h.amax(1) - 0.15 * p_c.amax(1)

    def _plan(self):
        """Choose one chunk (generate, action_dim) of normalised actions; returns (chunk, mode)."""
        mode = self._plan_mode if self.recover else 'guided'
        if self.recover and self.exhausted and mode not in POLICY_MODES:
            mode = 'exhausted'
        blocks, pred = self._propose(self.candidates)
        return self._choose(blocks, pred), mode

    def _choose(self, blocks, pred):
        """Best of the candidate chunks (n, generate, action_dim) given their rollouts (or None)."""
        if pred is not None:
            self._log_reach(pred)
        best = 0
        if len(blocks) > 1:
            stage = None
            if self.recover and (self._plan_mode in POLICY_MODES or self.exhausted):
                score = self._score_policy(pred)
            else:
                score = self._score_pred(pred)
                stage = self._stage_terms(pred) if self.stage_probes is not None else None
                if stage is not None and (self.stage_drop or self.stage_gain):
                    # penalties in units of the active subgoal's gap: dropping a box (drawdown 1) costs
                    # stage_drop gaps of squared latent distance, one stage of progress earns stage_gain gaps
                    score = score+self.gap[self.index]*(self.stage_drop*stage[0]-self.stage_gain*stage[1])
            self.last_distance = score
            best = int(score.argmin())
            self._log_select(pred, best, stage)
            if self.rrst and pred is not None:
                self._pred_queue = [pred[best, h].detach().clone() for h in range(min(self.execute, pred.size(1)))]
        elif self.rrst and pred is not None:
            self._pred_queue = [pred[0, h].detach().clone() for h in range(min(self.execute, pred.size(1)))]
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
        if self.scoring in ('forward', 'action'):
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
        if self.rrst:
            self._rrst_step(z)
        elif self.recover:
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
