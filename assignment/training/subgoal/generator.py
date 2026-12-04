"""Keyframe subgoal generator G: last C block latents -> next keyframe (type, latent, time-to-go),
and optionally (heads=2) the keyframe after it, for forward scoring over two subgoals.

Classify-then-regress: a type head picks which keyframe comes next; the goal head predicts the
next keyframe latent as a residual from the current latent, conditioned on that type (teacher-
forced in training, argmax at test time). Conditioning on the type keeps the regression from
averaging two different keyframes near a phase boundary. All latents are raw encoder latents
(the planner's distance space); normalization statistics are buffers set from training data.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn

from assignment.training.subgoal.labels import TYPES


@dataclass
class GeneratorConfig:
    latent_dim: int = 192
    context: int = 3
    width: int = 1024
    depth: int = 4
    types: int = len(TYPES)
    objects: int = 4
    dropout: float = .1
    heads: int = 1             # 2: also predict the keyframe after the next one
    kept_types: tuple = ()     # keyframe types trained on (empty: all); logits always span all types


class Block(nn.Module):
    def __init__(self, width, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(2*width, width))

    def forward(self, x):
        return x+self.net(x)


class SubgoalGenerator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, w = cfg.latent_dim, cfg.width
        self.register_buffer('z_mean', torch.zeros(d))
        self.register_buffer('z_std', torch.ones(d))
        self.inp = nn.Linear(cfg.context*d, w)
        self.trunk = nn.Sequential(*[Block(w, cfg.dropout) for _ in range(cfg.depth)], nn.LayerNorm(w))
        self.type_head = nn.Linear(w, cfg.types)
        self.object_head = nn.Linear(w, cfg.objects)
        self.tau_head = nn.Linear(w, 1)
        self.type_embed = nn.Embedding(cfg.types, w)
        self.goal_head = nn.Sequential(Block(w, cfg.dropout), Block(w, cfg.dropout), nn.LayerNorm(w), nn.Linear(w, d))
        if cfg.heads == 2:
            self.type2_head = nn.Linear(w, cfg.types)
            self.tau2_head = nn.Linear(w, 1)
            self.type2_embed = nn.Embedding(cfg.types, w)
            self.goal2_head = nn.Sequential(Block(w, cfg.dropout), Block(w, cfg.dropout), nn.LayerNorm(w),
                                            nn.Linear(w, d))

    def set_normalization(self, mean, std):
        self.z_mean.copy_(torch.as_tensor(mean))
        self.z_std.copy_(torch.as_tensor(std).clamp_min(1e-4))

    def forward(self, ctx, kf_type=None, kf_type2=None):
        """ctx: (B, C, D) raw latents, oldest first. kf_type(2): (B,) teacher-forced types or None (argmax)."""
        x = ((ctx.float()-self.z_mean)/self.z_std).flatten(1)
        h = self.trunk(self.inp(x))
        logits = self.type_head(h)
        if kf_type is None:
            kf_type = logits.argmax(-1)
        residual = self.goal_head(h+self.type_embed(kf_type))
        goal = ctx[:, -1].float()+residual*self.z_std
        out = dict(type_logits=logits, object_logits=self.object_head(h), log_tau=self.tau_head(h)[:, 0],
                   goal=goal, type=kf_type)
        if self.cfg.heads == 2:
            logits2 = self.type2_head(h)
            if kf_type2 is None:
                kf_type2 = logits2.argmax(-1)
            goal2 = ctx[:, -1].float()+self.goal2_head(h+self.type_embed(kf_type)+self.type2_embed(kf_type2))*self.z_std
            out.update(type2_logits=logits2, log_tau2=self.tau2_head(h)[:, 0], goal2=goal2, type2=kf_type2)
        return out

    @torch.no_grad()
    def predict(self, ctx):
        """Deployment: (goal (B, D), type (B,), type probabilities (B, T), tau in blocks (B,))."""
        out = self(ctx)
        return out['goal'], out['type'], out['type_logits'].softmax(-1), out['log_tau'].exp()-1

    @torch.no_grad()
    def predict_all(self, ctx):
        """Both heads: dict(goal, type, probs, tau[, goal2, type2, probs2, tau2]) (tau in blocks)."""
        out = self(ctx)
        res = dict(goal=out['goal'], type=out['type'], probs=out['type_logits'].softmax(-1), tau=out['log_tau'].exp()-1)
        if self.cfg.heads == 2:
            res.update(goal2=out['goal2'], type2=out['type2'], probs2=out['type2_logits'].softmax(-1),
                       tau2=out['log_tau2'].exp()-1)
        return res


def save_generator(path, model, info):
    torch.save(dict(state_dict=model.state_dict(), config=asdict(model.cfg), info=info), path)


def load_generator(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ckpt['config'])
    cfg['kept_types'] = tuple(cfg.get('kept_types') or ())
    model = SubgoalGenerator(GeneratorConfig(**cfg)).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt['info']
