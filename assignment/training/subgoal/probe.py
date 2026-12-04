"""Learnability probes on the keyframe dataset (go/no-go before training the generator).

From the current latent (C=1) or the last three block latents (C=3), linear and MLP probes predict:
  type       next keyframe type (10-way accuracy)
  target     next keyframe grasp-point xyz (cm error): where the hand should go next
  held       whether a box is lifted in the hand now (accuracy)
  boxes      xy of all four boxes now (cm error, permutation-matched: box identity is not visible)
Validation is by scene (labels.gen_split), reported overall and on post-failure frames.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.subgoal.labels import POST_FAILURE, TYPES

PERMS = torch.tensor(list(permutations(range(4))))


def load(path):
    path = Path(path)
    index = json.loads((path/'index.json').read_text())
    a = {k: np.load(path/f'{k}.npy') for k in ('z', 'next_kf', 'kf_type', 'kf_hand', 'kf_flags', 'frame_held',
                                                'frame_pose')}
    episode = np.zeros(index['frames'], np.int64)
    first = np.zeros(index['frames'], np.int64)
    split = np.zeros(index['frames'], bool)
    for i, e in enumerate(index['episodes']):
        s, n = e['start'], e['length']
        episode[s:s+n], first[s:s+n], split[s:s+n] = i, s, e['gen_split'] == 'val'
    if not split.any():  # tiny pilot sets: hold out the last scene
        seeds = np.array([e['scene_seed'] for e in index['episodes']])
        split = seeds[episode] == seeds.max()
    return index, a, first, split


def context(z, first, rows, c):
    back = np.arange(c-1, -1, -1)
    idx = np.maximum(rows[:, None]-back, first[rows][:, None])
    return z[idx].reshape(len(rows), -1)


def make(kind, d_in, d_out):
    if kind == 'linear':
        return nn.Linear(d_in, d_out)
    return nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, d_out))


def boxes_loss(pred, target):
    """Permutation-matched squared error over 4 boxes: pred, target (B, 4, 2) -> (B,)."""
    perm = pred[:, PERMS.to(pred.device)]                         # (B, 24, 4, 2)
    return (perm-target[:, None]).square().sum(-1).mean(-1).min(-1).values


def fit(kind, x_tr, x_va, task, y_tr, y_va, steps, device):
    out_dim = dict(type=len(TYPES), target=3, held=2, boxes=8)[task]
    model = make(kind, x_tr.shape[1], out_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    gen = torch.Generator(device).manual_seed(0)

    def loss_fn(out, y):
        if task in ('type', 'held'):
            return nn.functional.cross_entropy(out, y, reduction='none')
        if task == 'target':
            return (out-y).square().sum(-1)
        return boxes_loss(out.view(-1, 4, 2), y)
    for step in range(steps):
        i = torch.randint(len(x_tr), (2048,), device=device, generator=gen)
        loss = loss_fn(model(x_tr[i]), y_tr[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == steps*3//4:
            for g in opt.param_groups:
                g['lr'] *= .1
    with torch.no_grad():
        out = torch.cat([model(x_va[i:i+65536]) for i in range(0, len(x_va), 65536)])
        if task in ('type', 'held'):
            return (out.argmax(-1) == y_va).float().cpu().numpy()
        if task == 'target':
            return (out-y_va).norm(dim=-1).cpu().numpy()*100
        return boxes_loss(out.view(-1, 4, 2), y_va).sqrt().cpu().numpy()*100


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--out', type=Path, default=None, help='JSON report (default: <data>/probe.json)')
    args = p.parse_args()
    device = 'cuda'
    index, a, first, val = load(args.data)
    rows = np.flatnonzero(a['next_kf'] >= 0)
    tr, va = rows[~val[rows]], rows[val[rows]]
    z = a['z'].astype(np.float32)
    mean, std = z[tr].mean(0), z[tr].std(0)+1e-6
    z = (z-mean)/std
    kf = a['next_kf']
    post = (a['kf_flags'][kf[va]] & POST_FAILURE) > 0
    targets = dict(type=a['kf_type'][kf].astype(np.int64), target=a['kf_hand'][kf],
                   held=(a['frame_held'] >= 0).astype(np.int64), boxes=a['frame_pose'][:, :, :2])
    report = dict(data=str(args.data), train_frames=len(tr), val_frames=len(va), post_failure_val_frames=int(post.sum()))
    for c in (1, 3):
        x_tr = torch.from_numpy(context(z, first, tr, c)).to(device)
        x_va = torch.from_numpy(context(z, first, va, c)).to(device)
        for task, y in targets.items():
            y_tr, y_va = torch.from_numpy(y[tr]).to(device), torch.from_numpy(y[va]).to(device)
            for kind in ('linear', 'mlp'):
                score = fit(kind, x_tr, x_va, task, y_tr, y_va, args.steps, device)
                key = f'{task}/{kind}-c{c}'
                stat = (lambda s: dict(mean=float(s.mean()))) if task in ('type', 'held') else \
                    (lambda s: dict(median=float(np.median(s)), p90=float(np.percentile(s, 90))))
                report[key] = dict(all=stat(score), post_failure=stat(score[post]) if post.any() else None)
                print(key, json.dumps(report[key]), flush=True)
    # Per-type accuracy of the best type probe, to see which boundaries are hard.
    out = args.out or args.data/'probe.json'
    out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
