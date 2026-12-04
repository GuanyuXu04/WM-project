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

    def diag(self):
        """Per-block diagnostics for videos and block logs (never used for control)."""
        return {}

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


def integrate_prior(agent, x, z_ctx):
    """Euler integration of the policy's rectified-flow ODE from noise x (DFPolicy.sample with lag=0),
    with the policy under autocast (the precision it was trained in). Shared by the planners' step() and
    the batched evaluator (vec.py), so both engines run identical arithmetic."""
    h = x.size(1)
    for s in range(agent.n_steps):
        t_now, t_next = 1-s/agent.n_steps, 1-(s+1)/agent.n_steps
        with agent._autocast():
            v = agent.policy(z_ctx, x, torch.full((len(x), h), t_now, device=x.device)).float()
        x = x+(t_next-t_now)*v
    return x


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

    step() runs three phases that the batched evaluator (planning/vec.py) also drives separately,
    sharing one GPU batch across many episodes: observe(z) -> whether a chunk is needed;
    sample + world-model rollout of the candidates; _choose(blocks, pred) -> chunk; act(chunk) -> block.
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = self.goal = None
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)

    def clone(self):
        """A new agent sharing this one's (frozen) networks, with its own episode state and RNG.
        Call reset() on it before use."""
        import copy
        other = copy.copy(self)
        other.generator = torch.Generator(self.device)
        other.reset()
        return other

    def diag(self):
        out = dict(goal_index=self.index, goals=0 if self.goals is None else len(self.goals))
        if self.last_distance is not None:
            d = self.last_distance.float().cpu().numpy()
            out.update(best=float(d.min()), median=float(np.median(d)), worst=float(d.max()))
        return out

    def goal_index(self, z):
        while self.index < len(self.goals)-1 and \
                (z-self.goals[self.index]).square().sum() < self.tau*self.gap[self.index]:
            self.index += 1
        return self.index

    @torch.no_grad()
    def _encode(self, frames):
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)[:, None]
        with self._autocast():
            return self.encoder.encode(x)[:, 0].float()

    def _policy_context(self, n):
        ctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
        return torch.stack(ctx)[None].expand(n, -1, -1)

    def _sample_prior(self, n):
        """n candidate chunks (n, generate, action_dim) from the diffusion policy."""
        if self.lag:  # pyramid schedule: the policy's own sampler (not supported by the vec engine)
            return self.policy.sample(self._policy_context(n), self.generate, self.n_steps, self.lag, self.generator)
        noise = torch.randn(n, self.generate, self.policy.cfg.action_dim, device=self.device, generator=self.generator)
        return integrate_prior(self, noise, self._policy_context(n))

    def _observe_state(self, z):
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]

    @torch.no_grad()
    def observe(self, z):
        """Update the episode state with the latent of the current frame; True if a chunk must be planned."""
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        self._observe_state(z)
        self.goal = self.goals[self.goal_index(z)]
        return not self.queue

    @torch.no_grad()
    def _predict(self, blocks):
        """World-model rollout of candidate chunks (n, generate, action) from the real context."""
        n = len(blocks)
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
        return pred.float()

    def _score(self, pred):
        """(n,) candidate scores (lower is better) and the imagined step each one refers to."""
        d = (pred[:, -1]-self.goal).square().sum(-1)
        return d, torch.full_like(d, self.generate-1, dtype=torch.long)

    def _choose(self, blocks, pred):
        """Best of the candidate chunks given their world-model rollouts (pred is None for one candidate)."""
        if pred is None or len(blocks) == 1:
            return blocks[0]
        self.last_distance, self.last_when = self._score(pred)
        return blocks[int(self.last_distance.argmin())]

    @torch.no_grad()
    def act(self, chunk):
        """Queue a newly planned chunk (None when observe() returned False) and return the next block."""
        if chunk is not None:
            raw = np.clip(chunk[:self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block

    @torch.no_grad()
    def step(self, frame):
        chunk = None
        if self.observe(self._encode(frame[None])[0]):
            blocks = self._sample_prior(self.candidates)
            chunk = self._choose(blocks, self._predict(blocks) if self.candidates > 1 else None)
        return self.act(chunk)


class KeyframePlanningAgent(GoalPlanningAgent):
    """Planner whose subgoal is re-predicted at every replanning step by the keyframe generator.

    At each block:
      1. Encode the frame; the generator maps the last C latents to the next keyframe g1 (type,
         latent, time-to-go) and, with a two-head generator, the keyframe after it, g2.
      2. Draw `candidates` policy chunks and roll each forward in the world model (as GoalPlanningAgent).
      3. Score each candidate (lower is better; distances in units of the median keyframe gap^2):
           'min'    min_k ||z_hat_k - g1||^2 over the imagined horizon k = 1..generate (default)
           'final'  ||z_hat_generate - g1||^2 (the original endpoint score)
           'tau'    ||z_hat_k - g1||^2 at k = round(tau_hat), clamped to [1, generate]
           'fwd'    forward scoring as in goal-fwd: min over imagined steps k >= fwd_start and over
                    the window {g1, g2} of the distance, minus fwd_bonus for reaching g2 (so passing
                    through g1 towards g2 beats hovering at g1)
         hold_weight > 0 (needs readout) adds hold_weight * ||c(z_hat_k) - c(g_j)||^2 per step and
         subgoal, with c = readout [touching, holding] probabilities: candidates must reach the
         subgoal's contact state (e.g. fingers closed *around* a box, not next to it).
      4. Execute the first `execute` blocks of the best candidate.
    With a bank (subgoal.bank), diag() also reports warning signals. With a readout and/or decoder,
    video_diag() returns what the video shows of the subgoal (physical readout, decoded images).
    reset() ignores goal_frames/init_frame, so the evaluator's goal-agent call signature still works.
    """
    SCORES = ('min', 'final', 'tau', 'fwd')

    def __init__(self, policy_path, device='cuda', subgoal=None, bank=None, readout=None, decoder=None,
                 candidates=16, score='min', hold_weight=0., fwd_bonus=.05, fwd_start=2, **kwargs):
        if score not in self.SCORES:
            raise ValueError(f'score must be one of {self.SCORES}')
        from assignment.training.subgoal.generator import load_generator
        self.subgoal_net = None
        super().__init__(policy_path, device, candidates=candidates, **kwargs)
        if subgoal is None:
            raise ValueError('KeyframePlanningAgent needs subgoal=path/to/generator.pt')
        self.subgoal_net, info = load_generator(subgoal, device)
        self.types, self.gap2 = info['types'], float(info['gap2'])
        self.score, self.hold_weight, self.fwd_bonus, self.fwd_start = score, hold_weight, fwd_bonus, fwd_start
        self.bank = self.readout = self.decoder = None
        if bank:
            from assignment.training.subgoal.bank import load_bank
            self.bank = load_bank(bank, device)
        if readout:
            from assignment.training.subgoal.readout import load_readout
            self.readout = load_readout(readout, device)[0]
        if decoder:
            from assignment.training.subgoal.decoder import load_decoder
            self.decoder = load_decoder(decoder, device)[0]
        if hold_weight and self.readout is None:
            raise ValueError('hold_weight > 0 needs a readout (--readout)')
        self.reset()

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(seed=seed)
        self.context, self.type_history, self.record = [], [], {}
        self.goal2 = self.last_z = None

    def diag(self):
        return dict(self.record)

    def subgoal_input(self, z):
        """(C, D) generator input if z were observed now (does not change the agent's state)."""
        C = self.subgoal_net.cfg.context
        ctx = (self.context+[z])[-C:]
        return torch.stack([ctx[0]]*(C-len(ctx))+ctx)

    @staticmethod
    @torch.no_grad()
    def predict_subgoals(agents, zs):
        """Generator outputs for several agents in one batch -> list of dicts (goal, type, probs, tau, [goal2...])."""
        out = agents[0].subgoal_net.predict_all(torch.stack([a.subgoal_input(z) for a, z in zip(agents, zs)]))
        return [{k: v[i] for k, v in out.items()} for i in range(len(agents))]

    def _warnings(self, z, goal, conf, kf_type):
        """Warning signals relative to the generator's behaviour on held-out scripted frames."""
        from assignment.training.subgoal.bank import nearest
        out = dict(jump=float((goal-z).square().sum()/self.gap2))
        if self.bank is None:
            return out
        limit = self.bank['info']['thresholds']
        out.update(input_nn=float(nearest(z[None], self.bank['frames'])[0]/self.gap2),
                   goal_nn=float(nearest(goal[None], self.bank['keyframes'])[0]/self.gap2), limits=limit)
        out['warnings'] = [w for w, bad in (('unfamiliar_input', out['input_nn'] > limit['unfamiliar_input']),
                                            ('implausible_goal', out['goal_nn'] > limit['implausible_goal']),
                                            ('far_jump', out['jump'] > limit['far_jump']),
                                            ('unsure_phase', conf < limit['unsure_phase'])) if bad]
        return out

    @torch.no_grad()
    def observe(self, z, subgoal=None):
        """subgoal: precomputed generator outputs from predict_subgoals (batched evaluator)."""
        if subgoal is None:
            subgoal = self.predict_subgoals([self], [z])[0]
        C = self.subgoal_net.cfg.context
        self.context = (self.context+[z])[-C:]
        self._observe_state(z)
        self.last_z = z
        kf_type, conf, tau = int(subgoal['type']), float(subgoal['probs'].max()), float(subgoal['tau'])
        self.goal, self.goal2 = subgoal['goal'], subgoal.get('goal2')
        self.type_history = (self.type_history+[kf_type])[-3:]
        flicker = len(self.type_history) == 3 and self.type_history[0] == kf_type != self.type_history[1]
        self.record = dict(type=self.types[kf_type], type_id=kf_type, confidence=conf, tau=tau, flicker=flicker,
                           **self._warnings(z, self.goal, conf, kf_type))
        if self.goal2 is not None:
            self.record.update(type2=self.types[int(subgoal['type2'])], type2_id=int(subgoal['type2']),
                               tau2=float(subgoal['tau2']))
        if self.readout is not None:
            # What the latent says physically, now and at the subgoal (block log / analyze_blocks only).
            r = self.readout(torch.stack([z, self.goal]))
            hand = r['hand'].cpu().numpy().round(4)
            touch, held = r['touch_logit'].sigmoid().tolist(), r['held_logit'].sigmoid().tolist()
            self.record.update(now_hand=hand[0].tolist(), now_touch=round(touch[0], 3), now_held=round(held[0], 3),
                               goal_hand=hand[1].tolist(), goal_touch=round(touch[1], 3), goal_held=round(held[1], 3))
        return not self.queue

    def _score(self, pred):
        """(n,) candidate scores in keyframe-gap units (lower is better) and the imagined step used."""
        n = len(pred)
        if self.score in ('final', 'tau'):
            k = self.generate-1 if self.score == 'final' else min(max(int(round(self.record['tau'])), 1), self.generate)-1
            d = (pred[:, k]-self.goal).square().sum(-1)/self.gap2
            if self.hold_weight:
                d = d+self.hold_weight*(self.readout.contact(pred[:, k])-self.readout.contact(self.goal)).square().sum(-1)
            self.last_which = torch.zeros(n, dtype=torch.long, device=d.device)
            return d, torch.full((n,), k, device=d.device)
        goals = [self.goal]+([self.goal2] if self.score == 'fwd' and self.goal2 is not None else [])
        h0 = min(self.fwd_start, pred.size(1)-1) if self.score == 'fwd' else 0
        ph, G = pred[:, h0:], torch.stack(goals)
        d = (ph[:, :, None]-G[None, None]).square().sum(-1)/self.gap2              # (n, H, W)
        if self.hold_weight:
            c, cg = self.readout.contact(ph), self.readout.contact(G)                # (n, H, 2), (W, 2)
            d = d+self.hold_weight*(c[:, :, None]-cg[None, None]).square().sum(-1)
        d = d-self.fwd_bonus*torch.arange(len(goals), device=d.device, dtype=d.dtype)
        per, when = d.min(1)                                                        # over the horizon: (n, W)
        score, which = per.min(1)
        self.last_which = which
        return score, when.gather(1, which[:, None])[:, 0]+h0

    def _choose(self, blocks, pred):
        chunk = super()._choose(blocks, pred)
        if pred is not None and len(blocks) > 1:
            s = self.last_distance.float().cpu().numpy()
            best = int(s.argmin())
            self.record.update(best=float(s[best]), median=float(np.median(s)), worst=float(s.max()),
                               best_step=int(self.last_when[best])+1, best_target=int(self.last_which[best])+1)
        return chunk

    @torch.no_grad()
    def video_diag(self):
        """For recorded episodes only: the subgoal's physical readout (for the ghost render) and decoded
        images of the current latent and the subgoal (numpy, picklable)."""
        out = {}
        if self.readout is not None and self.goal is not None:
            r = self.readout(self.goal[None])
            out['ghost'] = dict(hand=r['hand'][0].cpu().numpy(), joints=r['joints'][0].cpu().numpy(),
                                held=float(r['held_logit'][0].sigmoid()), touch=float(r['touch_logit'][0].sigmoid()),
                                box=r['box'][0].cpu().numpy())
        if self.decoder is not None and self.goal is not None:
            out['decoded'] = self.decoder.decode_uint8(torch.stack([self.last_z, self.goal]))
        return out
