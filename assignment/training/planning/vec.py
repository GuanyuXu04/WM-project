"""Batched planning across many GoalPlanningAgent / DPSGoalAgent instances that share one set of networks.

The networks are small (policy ~39M, world model ~18M params) and a DPS replanning step is ~100
sequential tiny kernels (16 autoregressive world-model steps x 5 guided ODE steps, plus backward),
so a single agent leaves the GPU idle: one step costs ~the same at batch 4 as at batch 64, and
several processes sharing a GPU only add context-switch overhead. plan_batch() therefore runs the
replanning of every env in one batch, padded to a fixed size so the shapes never change (which lets
CUDA graphs replay instead of re-launching every kernel; see compile_networks()).

Equivalence with GoalPlanningAgent._plan, per agent:
  * each agent draws its initial noise from its own generator, in the same order as unbatched
    (so its sample sequence does not depend on which other agents share the batch);
  * the DPS loss is a sum of per-agent goal distances, so each row's gradient is the gradient of its
    own agent's loss, and the guidance gradient is normalised per row exactly as before;
  * candidates are chosen by each agent's own _choose (scoring, reach logging, last_distance).
Only floating-point rounding differs (batch-size dependent kernels, compiled fusion).
"""
from collections import defaultdict

import torch


def compile_networks(agent):
    """CUDA-graph the policy forward and the world-model predictor (shared by every clone).

    reduce-overhead mode records each fixed input shape once and replays it; predict's inputs are
    made contiguous because the autoregressive rollout slices its history window, and a stride
    change would otherwise force a recompile per step."""
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    if hasattr(torch._dynamo.config, 'recompile_limit'):
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    enc, pol = agent.encoder, agent.policy
    predict = torch.compile(enc.predict, mode='reduce-overhead', dynamic=False)
    enc.predict = lambda emb, act_emb: predict(emb.contiguous(), act_emb.contiguous())
    pol.forward = torch.compile(pol.forward, mode='reduce-overhead', dynamic=False)


def _pad(x, size):
    """Pad dim 0 of x to `size` rows by repeating row 0 (padded rows are computed and discarded)."""
    if len(x) == size:
        return x
    return torch.cat([x, x[:1].expand(size-len(x), *x.shape[1:])])


def _noise(agents, n, shape, device):
    return torch.cat([torch.randn(n, *shape, device=device, generator=a.generator) for a in agents])


def _context(agents, n):
    return torch.cat([a._policy_context(n) for a in agents])


def _past_actions(a, n):
    past = a.executed[len(a.executed)-len(a.frames)+1:] if len(a.frames) > 1 else []
    return torch.stack(past)[None].expand(n, -1, -1) if past else None


def _rollout_inputs(agents, n, blocks):
    """World-model context latents and action sequence of every agent's n candidate chunks."""
    frames = torch.cat([torch.stack(a.frames)[None].expand(n, -1, -1) for a in agents])
    acts = []
    for i, a in enumerate(agents):
        past = _past_actions(a, n)
        own = blocks[i*n:(i+1)*n]
        acts.append(own if past is None else torch.cat([past, own], 1))
    return frames, torch.cat(acts)


def _integrate_prior(a0, x, z_ctx, size):
    """Unguided Euler integration of the rectified-flow ODE (policy.sample with lag=0)."""
    pol = a0.policy
    rows = len(x)
    x, z_ctx = _pad(x, size), _pad(z_ctx, size)
    h = x.size(1)
    for s in range(a0.n_steps):
        t_now, t_next = 1-s/a0.n_steps, 1-(s+1)/a0.n_steps
        with a0._autocast():
            v = pol(z_ctx, x, torch.full((size, h), t_now, device=x.device)).float()
        x = x+(t_next-t_now)*v
    return x[:rows]


def _predict(agents, n, blocks, size):
    """Batched GoalPlanningAgent._predict for n candidates per agent."""
    a0 = agents[0]
    frames, acts = _rollout_inputs(agents, n, blocks)
    rows = len(frames)
    with a0._autocast():
        pred = a0.encoder.rollout(_pad(frames, size), a0.encoder.action_encoder(_pad(acts, size)), a0.generate)
    return pred[:rows].float()


def _dps(agents, n, size):
    """Batched DPSGoalAgent._propose (without its final _predict)."""
    a0 = agents[0]
    h, ad = a0.generate, a0.policy.cfg.action_dim
    rows = len(agents)*n
    x = _pad(_noise(agents, n, (h, ad), a0.device), size)
    z_ctx = _pad(_context(agents, n), size)
    for s in range(a0.n_steps):
        t_now, t_next = 1.0-s/a0.n_steps, 1.0-(s+1)/a0.n_steps
        with a0._autocast():
            v = a0.policy(z_ctx, x, torch.full((size, h), t_now, device=a0.device)).float()
        if t_now <= a0.guide_start:
            a_hat = (x-t_now*v).detach().requires_grad_(True)
            with torch.enable_grad():
                frames, acts = _rollout_inputs(agents, n, a_hat[:rows])
                with a0._autocast():
                    act_emb = a0.encoder.action_encoder(_pad(acts, size))
                    pred = a0._differentiable_rollout(_pad(frames, size), act_emb, h)[:rows].float()
                loss = sum(a._score_pred(pred[i*n:(i+1)*n]).sum() for i, a in enumerate(agents))
                loss.backward()
            grad = a_hat.grad
            grad = grad/grad.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1e-8)
            x = x+(t_next-t_now)*v-a0.guide_alpha*(1.0/a0.n_steps)*grad
        else:
            x = x+(t_next-t_now)*v
    return x[:rows].detach()


def supported(agent):
    from assignment.training.planning.agent import DPSGoalAgent, GoalPlanningAgent, NoiseOptGoalAgent
    return isinstance(agent, GoalPlanningAgent) and not isinstance(agent, NoiseOptGoalAgent) and \
        agent.lag == 0 and (type(agent) is GoalPlanningAgent or isinstance(agent, DPSGoalAgent))


@torch.no_grad()
def encode_batch(agents, frames, size):
    """Encode one frame per agent in a single (padded) batch -> list of latents."""
    a0 = agents[0]
    x = torch.from_numpy(frames).to(a0.device)[:, None]
    with a0._autocast():
        z = a0.encoder.encode(_pad(x, size))[:len(frames), 0].float()
    return list(z)


@torch.no_grad()
def plan_batch(agents, size):
    """Plan a chunk for every agent (all of one class/config, all needing a plan).

    size: max number of agents (fixed batch = size * candidates). Returns [(chunk, mode)]."""
    from assignment.training.planning.agent import DPSGoalAgent
    out = [None]*len(agents)
    a0 = agents[0]
    c = a0.candidates
    # pure-policy agents (no subgoal left): one unguided sample each
    done = [i for i, a in enumerate(agents) if a.recover and a.exhausted]
    if done:
        sub = [agents[i] for i in done]
        x = _integrate_prior(a0, _noise(sub, 1, (a0.generate, a0.policy.cfg.action_dim), a0.device),
                             _context(sub, 1), size)
        for k, i in enumerate(done):
            agents[i].last_distance = None
            out[i] = (x[k], 'exhausted')
    # planning agents, grouped by context length (only differs in an episode's first frames)
    groups = defaultdict(list)
    for i, a in enumerate(agents):
        if out[i] is None:
            groups[len(a.frames)].append(i)
    for idx in groups.values():
        sub = [agents[i] for i in idx]
        if isinstance(a0, DPSGoalAgent):
            blocks = _dps(sub, c, size*c)
        else:
            blocks = _integrate_prior(a0, _noise(sub, c, (a0.generate, a0.policy.cfg.action_dim), a0.device),
                                      _context(sub, c), size*c)
        pred = _predict(sub, c, blocks, size*c) if c > 1 else None
        for k, i in enumerate(idx):
            out[i] = (agents[i]._choose(blocks[k*c:(k+1)*c], None if pred is None else pred[k*c:(k+1)*c]),
                      'guided')
    return out
