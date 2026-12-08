"""Subgoal network: last C block latents -> the next subgoal latent g1 (the rule's next keyframe).

Plain regression, one output, no other heads, no dropout and no loss weights. The trainer minimizes
||g1_hat - g1||^2 in raw latent space, the distance the planner scores with ('min' scoring uses g1 only,
and the goal-conditioned policy is conditioned on g1).

    x      = (ctx - z_mean) / z_std                    ctx: (B, C, D) raw latents, oldest first
    h      = residual MLP trunk(flatten(x))
    g1_hat = z_now + head(h) * z_std                   z_now = ctx[:, -1]

z_mean / z_std are buffers set from the training frames (set_normalization). The output head starts
at zero, so an untrained network predicts "stay where you are" (g1_hat = z_now).

Planner API (keep stable):
    model, info = load_subgoal_net(path, device)
    model.cfg.context                                    number of input latents C
    model.predict_all(ctx) -> {'goal': (B, D)}           raw latents, no grad
    save_subgoal_net(path, model, info)
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn

SCHEMA = 'subgoal-net-v2'


@dataclass
class SubgoalNetConfig:
    latent_dim: int = 192
    context: int = 3
    width: int = 1024
    depth: int = 4


class Block(nn.Module):
    """Pre-LayerNorm residual MLP block."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), nn.SiLU(), nn.Linear(2*width, width))

    def forward(self, x):
        return x+self.net(x)


class SubgoalNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, w = cfg.latent_dim, cfg.width
        self.register_buffer('z_mean', torch.zeros(d))
        self.register_buffer('z_std', torch.ones(d))
        self.inp = nn.Linear(cfg.context*d, w)
        self.trunk = nn.Sequential(*[Block(w) for _ in range(cfg.depth)], nn.LayerNorm(w))
        self.head = nn.Linear(w, d)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def set_normalization(self, mean, std):
        self.z_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.z_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-4))

    def forward(self, ctx):
        """ctx: (B, C, D) raw latents, oldest first -> g1_hat (B, D) raw latent."""
        ctx = ctx.float()
        h = self.trunk(self.inp(((ctx-self.z_mean)/self.z_std).flatten(1)))
        return ctx[:, -1]+self.head(h)*self.z_std

    @torch.no_grad()
    def predict_all(self, ctx):
        return dict(goal=self(ctx))


def save_subgoal_net(path, model, info):
    torch.save(dict(schema=SCHEMA, state_dict=model.state_dict(), config=asdict(model.cfg), info=info), path)


def load_subgoal_net(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get('schema') != SCHEMA:
        raise ValueError(f'{path} is not a {SCHEMA} checkpoint (schema {ckpt.get("schema")!r})')
    model = SubgoalNet(SubgoalNetConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt['info']
