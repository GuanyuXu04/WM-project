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

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, scoring='endpoint', **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.candidates, self.tau = candidates, tau
        self.scoring = scoring
        self.goals = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        if goal_frames is not None and init_frame is None:
            raise ValueError('init_frame is required with goal_frames')
        super().reset(seed)
        self.frames, self.executed, self.index = [], [], 0
        self.last_distance = self.goals = self.gap = None
        if goal_frames is not None:
            self.goals = self._encode(np.asarray(goal_frames))
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = (self.goals-prev).square().sum(-1)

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

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate, self.n_steps,
                                        self.lag, self.generator)
            best = 0
            if n > 1:
                # Pair the C-1 earlier context frames with the C-1 blocks executed after them,
                # and the current frame with the n candidate chunks of length `generate`.
                past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                if self.scoring == 'forward':
                    remaining = self.goals[self.index:]
                    d = (pred.float()[:, :, None] - remaining[None, None]).square().sum(-1)
                    self.last_distance = d.min(dim=2).values.min(dim=1).values
                else:
                    self.last_distance = (pred[:, -1].float()-self.goals[self.index]).square().sum(-1)
                best = int(self.last_distance.argmin())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block


class CEMGoalPlanningAgent(GoalPlanningAgent):
    """Goal planner using CEM in action space with policy-seeded initialization.

    Round 1: sample N action chunks from the diffusion policy, score via the
    world model, select the top-K elite.
    Rounds 2+: fit a diagonal Gaussian to the elite actions, sample N candidates
    from it, score, select new elite.
    After all rounds: execute the best candidate seen across every round.

    The policy is used only in round 1 to seed the search in a physically
    plausible region of the 2000-D action space.  Subsequent rounds do standard
    CEM without the ODE, so there is no N(0,1) constraint.
    """

    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25,
                 cem_elite=6, cem_iters=3, resample_noise=0.15, **kwargs):
        super().__init__(policy_path, device, candidates=candidates, tau=tau, **kwargs)
        self.cem_elite = cem_elite
        self.cem_iters = cem_iters

    def _score_blocks(self, blocks, n):
        """World-model rollout scoring of action blocks."""
        past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        wm_frames = torch.stack(self.frames)[None].expand(n, -1, -1)
        with self._autocast():
            pred = self.encoder.rollout(wm_frames, self.encoder.action_encoder(acts), self.generate)
        if self.scoring == 'forward':
            remaining = self.goals[self.index:]
            d = (pred.float()[:, :, None] - remaining[None, None]).square().sum(-1)
            return d.min(dim=2).values.min(dim=1).values
        return (pred[:, -1].float() - self.goals[self.index]).square().sum(-1)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames + [z])[-ctx:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)

        if not self.queue:
            n = self.candidates
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            z_ctx = torch.stack(pctx)[None].expand(n, -1, -1)

            best_score = float('inf')
            best_actions = None
            mean = std = None

            for it in range(self.cem_iters):
                if it == 0:
                    blocks = self.policy.sample(z_ctx, self.generate, self.n_steps,
                                                self.lag, self.generator)
                else:
                    blocks = mean + std * torch.randn(
                        n, *mean.shape, device=self.device, generator=self.generator)

                scores = self._score_blocks(blocks, n)

                iter_best = int(scores.argmin())
                if scores[iter_best].item() < best_score:
                    best_score = scores[iter_best].item()
                    best_actions = blocks[iter_best]

                if it < self.cem_iters - 1:
                    k = min(self.cem_elite, n)
                    _, elite_idx = scores.topk(k, largest=False)
                    elite = blocks[elite_idx]
                    mean = elite.mean(0)
                    std = elite.std(0).clamp(min=0.01)

            self.last_distance = scores
            raw = np.clip(best_actions[:self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))

        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block


class GuidedGoalAgent(GoalPlanningAgent):
    """Base for agents that use differentiable world-model scoring to guide action generation.

    Disables parameter gradients on the frozen policy and world model,
    and provides a differentiable rollout + goal-distance loss for subclasses.
    """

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
        if self.scoring == 'forward':
            remaining = self.goals[self.index:]
            d = (pred.float()[:, :, None] - remaining[None, None]).square().sum(-1)
            return d.min(dim=2).values.min(dim=1).values.sum()
        return (pred[:, -1].float() - self.goals[self.index]).square().sum(-1).sum()

    def _score_final(self, blocks, n):
        """Non-differentiable scoring for final candidate selection."""
        past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
        if self.scoring == 'forward':
            remaining = self.goals[self.index:]
            d = (pred.float()[:, :, None] - remaining[None, None]).square().sum(-1)
            return d.min(dim=2).values.min(dim=1).values
        return (pred[:, -1].float() - self.goals[self.index]).square().sum(-1)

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

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx_wm = self.encoder.cfg.context
        self.frames = (self.frames + [z])[-ctx_wm:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)

        if not self.queue:
            n = self.candidates
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            z_ctx = torch.stack(pctx)[None].expand(n, -1, -1)
            h = self.generate
            device = z.device

            x = torch.randn(n, h, self.policy.cfg.action_dim, device=device, generator=self.generator)

            for s in range(self.n_steps):
                t_now = 1.0 - s / self.n_steps
                t_next = 1.0 - (s + 1) / self.n_steps
                t_tensor = torch.full((n, h), t_now, device=device)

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

            blocks = x
            best = 0
            if n > 1:
                self.last_distance = self._score_final(blocks, n)
                best = int(self.last_distance.argmin())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))

        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block


class NoiseOptGoalAgent(GuidedGoalAgent):
    """Goal planner using noise-space trajectory optimisation.

    Treats the deterministic rectified-flow ODE as a differentiable map
    G: a^T -> a^0 and optimises the initial noise a^T with Adam.  L2
    regularisation keeps a^T near the N(0,I) prior, constraining the
    generated actions to remain within the policy's support.
    """

    def __init__(self, policy_path, device='cuda', candidates=4, tau=.25,
                 opt_steps=5, opt_lr=0.01, opt_lam=0.01, scoring='endpoint', **kwargs):
        super().__init__(policy_path, device, candidates=candidates, tau=tau, scoring=scoring, **kwargs)
        self.opt_steps = opt_steps
        self.opt_lr = opt_lr
        self.opt_lam = opt_lam

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx_wm = self.encoder.cfg.context
        self.frames = (self.frames + [z])[-ctx_wm:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)

        if not self.queue:
            n = self.candidates
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            z_ctx = torch.stack(pctx)[None].expand(n, -1, -1)
            h = self.generate
            device = z.device

            a_T_init = torch.randn(n, h, self.policy.cfg.action_dim, device=device, generator=self.generator)

            with torch.enable_grad():
                a_T = a_T_init.clone().requires_grad_(True)
                opt = torch.optim.Adam([a_T], lr=self.opt_lr)
                for _ in range(self.opt_steps):
                    opt.zero_grad()
                    x = a_T
                    for s in range(self.n_steps):
                        t_now = 1.0 - s / self.n_steps
                        t_next = 1.0 - (s + 1) / self.n_steps
                        t_tensor = torch.full((n, h), t_now, device=device)
                        x = self._ode_step(x, t_tensor, z_ctx, t_next - t_now)
                    loss = self._goal_loss(x, n) + self.opt_lam * a_T.square().sum()
                    loss.backward()
                    opt.step()

            x = a_T.detach()
            for s in range(self.n_steps):
                t_now = 1.0 - s / self.n_steps
                t_next = 1.0 - (s + 1) / self.n_steps
                t_tensor = torch.full((n, h), t_now, device=device)
                with self._autocast():
                    v = self.policy(z_ctx, x, t_tensor).float()
                x = x + (t_next - t_now) * v

            blocks = x
            best = 0
            if n > 1:
                self.last_distance = self._score_final(blocks, n)
                best = int(self.last_distance.argmin())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))

        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block
