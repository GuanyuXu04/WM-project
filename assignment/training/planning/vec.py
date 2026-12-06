"""Batched planning across many planner agents that share one set of networks (the 'vec' engine).

The networks are small (policy ~39M, world model ~18M, subgoal generator ~26M params), so a single
agent leaves the GPU idle: one step costs about the same at batch 16 as at batch 256, and several
processes sharing a GPU only add context-switch overhead. The evaluator therefore runs one GPU
process that encodes every running episode's frame, predicts their subgoals and plans their chunks in
shared batches, padded to a fixed size so shapes never change (CUDA graphs can then replay instead of
re-launching every kernel; see compile_networks()), while CPU worker processes step the simulators.

Equivalence with the agents' own step(), per agent:
  * each agent draws its initial noise from its own generator, in the same order as unbatched,
    so its samples do not depend on which other agents share the batch;
  * candidates are chosen by each agent's own _choose (scoring, diagnostics).
Only floating-point rounding differs (batch-size dependent kernels, compiled fusion), so results match
the per-episode ('proc') engine statistically, not bit for bit.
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


def supported(agent):
    from assignment.training.planning.agent import GoalPlanningAgent
    return isinstance(agent, GoalPlanningAgent) and agent.lag == 0


def _pad(x, size):
    """Pad dim 0 of x to `size` rows by repeating row 0 (padded rows are computed and discarded)."""
    if len(x) == size:
        return x
    return torch.cat([x, x[:1].expand(size-len(x), *x.shape[1:])])


@torch.no_grad()
def encode_batch(agents, frames, size):
    """Encode one frame per agent in a single (padded) batch -> list of latents."""
    a0 = agents[0]
    x = torch.from_numpy(frames).to(a0.device)[:, None]
    with a0._autocast():
        z = a0.encoder.encode(_pad(x, size))[:len(frames), 0].float()
    return list(z)


@torch.no_grad()
def observe_batch(agents, zs, subgoals=None):
    """agent.observe(z) for every agent (keyframe agents and subgoal-network agents get their subgoals from
    one batched network call). subgoals: optional per-agent external subgoals (rule latents: dict(goal, goal2,
    valid2, source)), used as given. Returns the indices of agents that need a new chunk."""
    from assignment.training.planning.agent import ExternalSubgoalAgent, KeyframePlanningAgent
    subgoals = list(subgoals) if subgoals is not None else [None]*len(agents)
    keyframe = [i for i, a in enumerate(agents) if isinstance(a, KeyframePlanningAgent)]
    if keyframe:
        out = KeyframePlanningAgent.predict_subgoals([agents[i] for i in keyframe], [zs[i] for i in keyframe])
        for i, sg in zip(keyframe, out):
            subgoals[i] = sg
    net = [i for i, a in enumerate(agents)
           if isinstance(a, ExternalSubgoalAgent) and a.subgoal_net is not None and subgoals[i] is None]
    if net:
        out = ExternalSubgoalAgent.predict_subgoals([agents[i] for i in net], [zs[i] for i in net])
        for i, sg in zip(net, out):
            subgoals[i] = sg
    need = []
    for i, (a, z) in enumerate(zip(agents, zs)):
        busy = a.observe(z, subgoals[i]) if subgoals[i] is not None else a.observe(z)
        if busy:
            need.append(i)
    return need


def _integrate_prior(a0, x, z_ctx, size, goal=None):
    """agent.integrate_prior on a batch padded to `size` rows (fixed shapes for CUDA graphs).
    goal: (rows, goal_dim) z-scored goals for a goal-conditioned policy, or None."""
    from assignment.training.planning.agent import integrate_prior
    return integrate_prior(a0, _pad(x, size), _pad(z_ctx, size), None if goal is None else _pad(goal, size))[:len(x)]


def _predict(agents, n, blocks, size):
    """Batched GoalPlanningAgent._predict for n candidates per agent."""
    a0 = agents[0]
    frames = torch.cat([torch.stack(a.frames)[None].expand(n, -1, -1) for a in agents])
    acts = []
    for i, a in enumerate(agents):
        past = a.executed[len(a.executed)-len(a.frames)+1:] if len(a.frames) > 1 else []
        own = blocks[i*n:(i+1)*n]
        acts.append(torch.cat([torch.stack(past)[None].expand(n, -1, -1), own], 1) if past else own)
    rows = len(frames)
    with a0._autocast():
        pred = a0.encoder.rollout(_pad(frames, size), a0.encoder.action_encoder(_pad(torch.cat(acts), size)),
                                  a0.generate)
    return pred[:rows].float()


@torch.no_grad()
def plan_batch(agents, size):
    """Plan a chunk for every agent (all clones of one template, all needing a plan).

    size: max number of agents (fixed batch = size * candidates). Returns the chosen chunks."""
    out = [None]*len(agents)
    a0 = agents[0]
    c = a0.candidates
    # The world-model context length differs only in an episode's first frames; group by it so every
    # rollout in a batch has the same shape.
    groups = defaultdict(list)
    for i, a in enumerate(agents):
        groups[len(a.frames)].append(i)
    for idx in groups.values():
        sub = [agents[i] for i in idx]
        noise = torch.cat([torch.randn(c, a0.generate, a0.policy.cfg.action_dim, device=a0.device,
                                       generator=a.generator) for a in sub])
        goal = torch.cat([a._policy_goal(c) for a in sub]) if a0.policy_goal else None
        blocks = _integrate_prior(a0, noise, torch.cat([a._policy_context(c) for a in sub]), size*c, goal)
        pred = _predict(sub, c, blocks, size*c) if c > 1 else None
        for k, i in enumerate(idx):
            out[i] = agents[i]._choose(blocks[k*c:(k+1)*c], None if pred is None else pred[k*c:(k+1)*c])
    return out
