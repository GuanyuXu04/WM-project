"""Stack-count probe on frozen world-model latents: p(number of boxes in the stack | z).

Labels are member.sum(1) from evaluate.py --save-latents episodes (boxes that are part of the stack
structure), across 0..CLASSES-1 (default CLASSES=5 for 0, 1, 2, 3, 4 stacked boxes). Context 1 (one
latent), so it can be applied to every imagined latent of a world-model rollout. Trains fine on CPU.

    python -m assignment.training.planning.count_probe \\
        --train planning_eval/planning_eval_old/probe-train-df \\
        --test planning_eval/planning_eval_old/probe-test-goalfwd \\
        --out checkpoints/probe/count5-mlp-c1.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assignment.training.planning.probe import load_dir

CLASSES = 5  # 0, 1, 2, 3, 4


def make_model(dim, classes=CLASSES):
    return nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, classes))


def episode_labels(e, classes=CLASSES):
    """Per-frame stack count in 0..classes-1.

    In 4-box episodes, StackTaskEnv terminates 2 frames after hand contact clears; frames immediately
    preceding member.sum()==4 where holding is already False already have all 4 boxes resting stably
    on the tower (only fingertip retraction remains), so labeling them 4 removes false 3-vs-4 boundary
    supervision right at placement release.
    """
    c = np.minimum(e['member'].sum(1), classes-1).astype(np.int64)
    if classes >= 5 and 'holding' in e:
        h = e['holding'].astype(bool)
        for t4 in np.flatnonzero(c == 4):
            t = t4 - 1
            while t >= 0 and not h[t] and c[t] == 3:
                c[t] = 4
                t -= 1
    return c


def arrays(eps, classes=CLASSES):
    X = np.concatenate([e['z'].astype(np.float32) for e in eps])
    y = np.concatenate([episode_labels(e, classes) for e in eps])
    return X, y


class CountProbe:
    """Loaded probe. expected(z): E[count] for raw latents (..., d)."""

    def __init__(self, path, device='cpu'):
        ck = torch.load(path, map_location=device, weights_only=False)
        out_bias = ck['state_dict'].get('3.bias')
        self.classes = int(ck.get('classes', len(out_bias) if out_bias is not None else CLASSES))
        self.model = make_model(len(ck['mean']), self.classes).to(device)
        self.model.load_state_dict(ck['state_dict'])
        self.model.eval()
        self.mean = torch.tensor(ck['mean'], device=device)
        self.std = torch.tensor(ck['std'], device=device)
        self.levels = torch.arange(self.classes, dtype=torch.float32, device=device)

    @torch.no_grad()
    def probs(self, z):
        z = torch.as_tensor(z, dtype=torch.float32, device=self.mean.device)
        return self.model((z-self.mean)/self.std).softmax(-1)

    @torch.no_grad()
    def expected(self, z):
        return self.probs(z) @ self.levels


def evaluate(model, X, y, mean, std, classes=CLASSES):
    model.eval()
    with torch.no_grad():
        p = model(torch.from_numpy((X-mean)/std)).softmax(-1).numpy()
    pred = p.argmax(1)
    exp = p @ np.arange(classes)
    per = {int(k): round(float((pred[y == k] == k).mean()), 3) for k in np.unique(y)}
    return float((pred == y).mean()), float(np.abs(exp-y).mean()), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', nargs='+', required=True)
    ap.add_argument('--test', nargs='*', default=[])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--classes', type=int, default=CLASSES)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--val-frac', type=float, default=.15)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    classes = args.classes
    torch.manual_seed(args.seed)
    eps = [e for d in args.train for e in load_dir(d)]
    rng = np.random.default_rng(args.seed)
    # Stratified scene split by max count reached so rare 4-box scenes appear in both train and val
    scene_max = {}
    for e in eps:
        s = int(e['scene_seed'])
        m = int(episode_labels(e, classes).max())
        scene_max[s] = max(scene_max.get(s, 0), m)
    val_scenes = set()
    for k in range(classes):
        sk = sorted(s for s, m in scene_max.items() if m == k)
        if len(sk) >= 2:
            n_val = max(1, int(round(len(sk)*args.val_frac)))
            val_scenes.update(rng.choice(sk, n_val, replace=False).tolist())
    tr = [e for e in eps if int(e['scene_seed']) not in val_scenes]
    va = [e for e in eps if int(e['scene_seed']) in val_scenes]
    X, y = arrays(tr, classes)
    Xv, yv = arrays(va, classes)
    mean, std = X.mean(0), X.std(0)+1e-6
    print(f'train {len(tr)} eps / {len(X)} frames, class counts {np.bincount(y, minlength=classes)}')
    print(f'val   {len(va)} eps / {len(Xv)} frames, class counts {np.bincount(yv, minlength=classes)}')
    model = make_model(X.shape[1], classes)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    freq = np.bincount(y, minlength=classes).astype(np.float32)
    w = torch.from_numpy((freq.sum()/np.maximum(freq, 1)/classes)**.5)  # soften the class imbalance
    Xt, yt = torch.from_numpy((X-mean)/std), torch.from_numpy(y)
    best, best_state = 1e9, None
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 1024):
            b = perm[i:i+1024]
            loss = nn.functional.cross_entropy(model(Xt[b]), yt[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc, mae, per = evaluate(model, Xv, yv, mean, std, classes)
        score = mae - 0.2*float(np.mean(list(per.values())))
        if score < best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
        print(f'epoch {epoch:2d}  val acc {acc:.3f}  |E[count]-count| {mae:.3f}  per-class {per}')
    model.load_state_dict(best_state)
    # Post-hoc logit adjustment (Menon et al., ICLR 2021): remove residual sqrt-frequency prior bias
    eff_mass = np.maximum(freq, 1.)*w.numpy()
    log_prior = torch.from_numpy(np.log(eff_mass/eff_mass.mean()).astype(np.float32))
    with torch.no_grad():
        model[-1].bias.sub_(log_prior)
    for d in args.test:
        acc, mae, per = evaluate(model, *arrays(load_dir(d), classes), mean, std, classes)
        print(f'test {d}: acc {acc:.3f}  |E[count]-count| {mae:.3f}  per-class {per}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), mean=mean, std=std, classes=classes), args.out)
    print('saved', args.out)


if __name__ == '__main__':
    main()
