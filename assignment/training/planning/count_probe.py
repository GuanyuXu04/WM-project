"""Stack-count probe on frozen world-model latents: p(number of boxes in the stack | z).

Labels are member.sum(1) from evaluate.py --save-latents episodes (boxes that are part of the stack
structure), capped at CLASSES-1 because 3+ stacks are rare in policy data. Context 1 (one latent), so
it can be applied to every imagined latent of a world-model rollout. Trains fine on CPU.

    python -m assignment.training.planning.count_probe \\
        --train planning_eval/planning_eval_old/probe-train-df \\
        --test planning_eval/planning_eval_old/probe-test-goalfwd \\
        --out checkpoints/probe/count-mlp-c1.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.planning.probe import load_dir

CLASSES = 4  # 0, 1, 2, 3+


def make_model(dim):
    return nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, CLASSES))


def arrays(eps):
    X = np.concatenate([e['z'].astype(np.float32) for e in eps])
    y = np.concatenate([np.minimum(e['member'].sum(1), CLASSES-1) for e in eps]).astype(np.int64)
    return X, y


class CountProbe:
    """Loaded probe. expected(z): E[count] for raw latents (..., d)."""

    def __init__(self, path, device='cpu'):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.model = make_model(len(ck['mean'])).to(device)
        self.model.load_state_dict(ck['state_dict'])
        self.model.eval()
        self.mean = torch.tensor(ck['mean'], device=device)
        self.std = torch.tensor(ck['std'], device=device)
        self.levels = torch.arange(CLASSES, dtype=torch.float32, device=device)

    @torch.no_grad()
    def probs(self, z):
        z = torch.as_tensor(z, dtype=torch.float32, device=self.mean.device)
        return self.model((z-self.mean)/self.std).softmax(-1)

    @torch.no_grad()
    def expected(self, z):
        return self.probs(z) @ self.levels


def evaluate(model, X, y, mean, std):
    model.eval()
    with torch.no_grad():
        p = model(torch.from_numpy((X-mean)/std)).softmax(-1).numpy()
    pred = p.argmax(1)
    exp = p @ np.arange(CLASSES)
    per = {int(k): round(float((pred[y == k] == k).mean()), 3) for k in np.unique(y)}
    return float((pred == y).mean()), float(np.abs(exp-y).mean()), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', nargs='+', required=True)
    ap.add_argument('--test', nargs='*', default=[])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--val-frac', type=float, default=.15)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    eps = [e for d in args.train for e in load_dir(d)]
    rng = np.random.default_rng(args.seed)
    scenes = sorted({int(e['scene_seed']) for e in eps})
    val_scenes = set(rng.choice(scenes, max(1, int(len(scenes)*args.val_frac)), replace=False).tolist())
    tr = [e for e in eps if int(e['scene_seed']) not in val_scenes]
    va = [e for e in eps if int(e['scene_seed']) in val_scenes]
    X, y = arrays(tr)
    Xv, yv = arrays(va)
    mean, std = X.mean(0), X.std(0)+1e-6
    print(f'train {len(tr)} eps / {len(X)} frames, class counts {np.bincount(y, minlength=CLASSES)}')
    model = make_model(X.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    freq = np.bincount(y, minlength=CLASSES).astype(np.float32)
    w = torch.from_numpy((freq.sum()/np.maximum(freq, 1)/CLASSES)**.5)  # soften the class imbalance
    Xt, yt = torch.from_numpy((X-mean)/std), torch.from_numpy(y)
    best, best_state = -1., None
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 1024):
            b = perm[i:i+1024]
            loss = nn.functional.cross_entropy(model(Xt[b]), yt[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc, mae, per = evaluate(model, Xv, yv, mean, std)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        print(f'epoch {epoch:2d}  val acc {acc:.3f}  |E[count]-count| {mae:.3f}  per-class {per}')
    model.load_state_dict(best_state)
    for d in args.test:
        acc, mae, per = evaluate(model, *arrays(load_dir(d)), mean, std)
        print(f'test {d}: acc {acc:.3f}  |E[count]-count| {mae:.3f}  per-class {per}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), mean=mean, std=std, classes=CLASSES), args.out)
    print('saved', args.out)


if __name__ == '__main__':
    main()
