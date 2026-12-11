"""Subgoal network: last C block latents -> the next subgoal latent g1 (the rule's next keyframe).

Plain regression, one output, no other heads, no dropout and no loss weights. The trainer minimizes
||g1_hat - g1||^2 in raw latent space, the distance the planner scores with ('min' scoring uses g1 only,
and the goal-conditioned policy is conditioned on g1).

    x      = (ctx - z_mean) / z_std                    ctx: (B, C, D) raw latents, oldest first
    h      = residual MLP trunk(flatten(x))
    g1_hat = z_now + head(h) * z_std                   z_now = ctx[:, -1]

z_mean / z_std are buffers set from the training frames (set_normalization). The output head starts
at zero, so an untrained network predicts "stay where you are" (g1_hat = z_now).

Options (2026-12-10): first_frame prepends the episode's first latent z_0 to the input (a layout memory, MEMO
F20); n_classes > 0 makes the regressor class-conditioned (one-hot decision appended to the input): model B is a
DecisionNet classifier plus such a regressor (TwoStage, schema subgoal-net-v3), model A the plain regressor.

Planner API (keep stable):
    model, info = load_subgoal_net(path, device)         SubgoalNet (A) or TwoStage (B)
    model.cfg.context, model.cfg.first_frame             input: [z_0 if first_frame] + the last C latents
    model.predict_all(ctx) -> {'goal': (B, D)}           raw latents, no grad (B: the classifier's argmax)
    save_subgoal_net(path, model, info) / save_two_stage(path, classifier, regressor, info)
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn

SCHEMA = 'subgoal-net-v2'
SCHEMA_B = 'subgoal-net-v3'


@dataclass
class SubgoalNetConfig:
    latent_dim: int = 192
    context: int = 3
    width: int = 1024
    depth: int = 4
    first_frame: bool = False
    n_classes: int = 0

    @property
    def inputs(self):
        return self.context+int(self.first_frame)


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
        self.inp = nn.Linear(cfg.inputs*d+cfg.n_classes, w)
        self.trunk = nn.Sequential(*[Block(w) for _ in range(cfg.depth)], nn.LayerNorm(w))
        self.head = nn.Linear(w, d)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def set_normalization(self, mean, std):
        self.z_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.z_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-4))

    def forward(self, ctx, cls=None):
        """ctx: (B, C, D) raw latents, oldest first (z_0 first if first_frame) -> g1_hat (B, D) raw latent.
        cls: (B,) decision classes for a class-conditioned regressor (n_classes > 0)."""
        ctx = ctx.float()
        x = ((ctx-self.z_mean)/self.z_std).flatten(1)
        if self.cfg.n_classes:
            x = torch.cat([x, nn.functional.one_hot(cls.long(), self.cfg.n_classes).float()], 1)
        h = self.trunk(self.inp(x))
        return ctx[:, -1]+self.head(h)*self.z_std

    @torch.no_grad()
    def predict_all(self, ctx):
        return dict(goal=self(ctx))


class DecisionNet(nn.Module):
    """Classifier over decision classes (subgoal/decision.py) from the same inputs as SubgoalNet."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, w = cfg.latent_dim, cfg.width
        self.register_buffer('z_mean', torch.zeros(d))
        self.register_buffer('z_std', torch.ones(d))
        self.inp = nn.Linear(cfg.inputs*d, w)
        self.trunk = nn.Sequential(*[Block(w) for _ in range(cfg.depth)], nn.LayerNorm(w))
        self.head = nn.Linear(w, cfg.n_classes)

    set_normalization = SubgoalNet.set_normalization

    def forward(self, ctx):
        return self.head(self.trunk(self.inp(((ctx.float()-self.z_mean)/self.z_std).flatten(1))))


class TwoStage(nn.Module):
    """Model B: decision = classifier(ctx); goal = regressor(ctx, decision)."""

    def __init__(self, classifier, regressor):
        super().__init__()
        self.classifier, self.regressor = classifier, regressor
        self.cfg = regressor.cfg

    def forward(self, ctx, cls=None):
        return self.regressor(ctx, self.classifier(ctx).argmax(-1) if cls is None else cls)

    @torch.no_grad()
    def predict_all(self, ctx, cls=None):
        logits = self.classifier(ctx)
        cls = logits.argmax(-1) if cls is None else cls
        return dict(goal=self.regressor(ctx, cls), logits=logits, cls=cls)


def save_subgoal_net(path, model, info):
    torch.save(dict(schema=SCHEMA, state_dict=model.state_dict(), config=asdict(model.cfg), info=info), path)


def save_two_stage(path, classifier, regressor, info):
    torch.save(dict(schema=SCHEMA_B, classifier=classifier.state_dict(), regressor=regressor.state_dict(),
                    classifier_config=asdict(classifier.cfg), config=asdict(regressor.cfg), info=info), path)


def load_subgoal_net(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get('schema') == SCHEMA_B:
        cls = DecisionNet(SubgoalNetConfig(**ckpt['classifier_config'])).to(device)
        reg = SubgoalNet(SubgoalNetConfig(**ckpt['config'])).to(device)
        cls.load_state_dict(ckpt['classifier'])
        reg.load_state_dict(ckpt['regressor'])
        return TwoStage(cls, reg).eval(), ckpt['info']
    if ckpt.get('schema') != SCHEMA:
        raise ValueError(f'{path} is not a {SCHEMA} checkpoint (schema {ckpt.get("schema")!r})')
    model = SubgoalNet(SubgoalNetConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt['info']
