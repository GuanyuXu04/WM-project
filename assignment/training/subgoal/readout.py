"""Latent -> physical state readout (what a latent, e.g. a generated subgoal, means physically).

Predicts from one 192-D encoder latent:
  hand     grasp point xyz (m)                      (signals.hand_point)
  joints   25 joint positions (3 wrist slides + 22 finger joints, proprio[:25])
  held     probability that a box is lifted in the hand
  touch    probability that >= 2 hand parts press a box
  box      xyz of the held box (trained only where a box is held)
Used for the scene-invariant subgoal view (re-render the current scene with the hand at the
subgoal) and for the planner's contact/holding consistency term. Trained on block frames and
keyframes of a render_encode dataset (after subgoal.add_touch); validated on held-out scenes.

  python -m assignment.training.subgoal.readout --data dataset/keyframes/scripted-train-latents \
      --out checkpoints/keyframe/readout
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class ReadoutConfig:
    latent_dim: int = 192
    width: int = 768
    depth: int = 3


class Readout(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, w = cfg.latent_dim, cfg.width
        for name, size in (('z', d), ('hand', 3), ('joints', 25), ('box', 3)):
            self.register_buffer(f'{name}_mean', torch.zeros(size))
            self.register_buffer(f'{name}_std', torch.ones(size))
        layers = [nn.Linear(d, w), nn.GELU()]
        for _ in range(cfg.depth-1):
            layers += [nn.LayerNorm(w), nn.Linear(w, w), nn.GELU()]
        self.trunk = nn.Sequential(*layers)
        self.out = nn.Linear(w, 3+25+2+3)

    def forward(self, z):
        h = self.trunk((z.float()-self.z_mean)/self.z_std)
        o = self.out(h)
        return dict(hand=o[..., :3]*self.hand_std+self.hand_mean, joints=o[..., 3:28]*self.joints_std+self.joints_mean,
                    held_logit=o[..., 28], touch_logit=o[..., 29], box=o[..., 30:33]*self.box_std+self.box_mean,
                    _norm=o)

    @torch.no_grad()
    def contact(self, z):
        """(..., 2) probabilities [touch, held] (the planner's consistency term)."""
        o = self(z)
        return torch.stack([o['touch_logit'].sigmoid(), o['held_logit'].sigmoid()], -1)


def save_readout(path, model, info):
    torch.save(dict(state_dict=model.state_dict(), config=asdict(model.cfg), info=info), path)


def load_readout(path, device='cpu'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = Readout(ReadoutConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt['info']


def load_arrays(path):
    path = Path(path)
    index = json.loads((path/'index.json').read_text())
    split_f = np.zeros(index['frames'], bool)
    split_k = np.zeros(index['keyframes'], bool)
    for e in index['episodes']:
        val = e['gen_split'] == 'val'
        split_f[e['start']:e['start']+e['length']] = val
        split_k[e['kf_start']:e['kf_start']+e['kf_count']] = val
    a = {}
    for prefix, src in (('frame', 'z'), ('kf', 'kf_z')):
        a[prefix] = dict(z=np.load(path/f'{src}.npy'), hand=np.load(path/f'{prefix}_hand.npy'),
                         joints=np.load(path/f'{prefix}_joints.npy'), held=np.load(path/f'{prefix}_held.npy') >= 0,
                         touch=np.load(path/f'{prefix}_touch.npy'), box=np.load(path/f'{prefix}_held_xyz.npy'))
    a['frame']['val'], a['kf']['val'] = split_f, split_k
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=15000)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    a = load_arrays(args.data)
    # Training pool: frames + keyframes of training scenes (keyframes oversampled x4: the subgoals live there).
    cat = lambda key, split: np.concatenate([a['frame'][key][a['frame']['val'] == split]]
                                            + [a['kf'][key][a['kf']['val'] == split]]*4)
    t = lambda x, dtype=torch.float32: torch.from_numpy(np.ascontiguousarray(x)).to(device, dtype)
    train = {k: t(cat(k, False)) for k in ('z', 'hand', 'joints', 'held', 'touch', 'box')}
    val = {k: t(a['kf'][k][a['kf']['val']]) for k in ('z', 'hand', 'joints', 'held', 'touch', 'box')}
    model = Readout(ReadoutConfig()).to(device)
    stats = lambda x: (x.mean(0), x.std(0).clamp_min(1e-4))
    for name, x in (('z', train['z']), ('hand', train['hand']), ('joints', train['joints']),
                    ('box', train['box'][train['held'] > 0])):
        m, s = stats(x)
        getattr(model, f'{name}_mean').copy_(m)
        getattr(model, f'{name}_std').copy_(s)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: .5*(1+math.cos(math.pi*min(1., s/args.steps))))
    gen = torch.Generator(device).manual_seed(args.seed)
    n = len(train['z'])

    def loss_fn(b):
        o = model(b['z'])
        norm = o['_norm']
        hand = (norm[:, :3]-(b['hand']-model.hand_mean)/model.hand_std).square().mean(-1)
        joints = (norm[:, 3:28]-(b['joints']-model.joints_mean)/model.joints_std).square().mean(-1)
        box = ((norm[:, 30:33]-(b['box']-model.box_mean)/model.box_std).square().mean(-1)*b['held']).nan_to_num()
        return (hand+joints+box+F.binary_cross_entropy_with_logits(o['held_logit'], b['held'], reduction='none')
                + F.binary_cross_entropy_with_logits(o['touch_logit'], b['touch'], reduction='none')).mean()

    @torch.no_grad()
    def evaluate():
        model.eval()
        o = model(val['z'])
        held = val['held'] > 0
        out = dict(hand_cm_median=float((o['hand']-val['hand']).norm(dim=-1).median()*100),
                   hand_cm_p90=float((o['hand']-val['hand']).norm(dim=-1).quantile(.9)*100),
                   wrist_cm_median=float((o['joints'][:, :3]-val['joints'][:, :3]).norm(dim=-1).median()*100),
                   finger_rad_mae=float((o['joints'][:, 3:]-val['joints'][:, 3:]).abs().mean()),
                   held_acc=float(((o['held_logit'] > 0) == held).float().mean()),
                   touch_acc=float(((o['touch_logit'] > 0) == (val['touch'] > 0)).float().mean()),
                   box_cm_median=float((o['box'][held]-val['box'][held]).norm(dim=-1).median()*100) if held.any() else None)
        model.train()
        return out
    t0 = time.time()
    for step in range(1, args.steps+1):
        i = torch.randint(n, (args.batch,), device=device, generator=gen)
        b = {k: v[i] for k, v in train.items()}
        b['box'] = torch.nan_to_num(b['box'])
        loss = loss_fn(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 3000 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=float(loss.detach()), seconds=round(time.time()-t0), eval=evaluate())),
                  flush=True)
    report = evaluate()
    save_readout(args.out/'readout.pt', model, dict(data=str(args.data), eval_on='held-out-scene keyframes', **report))
    (args.out/'metrics.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(stage='done', **report), indent=1))


if __name__ == '__main__':
    main()
