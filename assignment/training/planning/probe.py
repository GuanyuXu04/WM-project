"""Train and evaluate a "box in hand" probe on frozen world-model latents.

Data comes from evaluate.py --save-latents (one .npz per episode under planning_eval/RUN/latents/).
Train on train-split scenes (e.g. --kind df --split train) and test on planner rollouts on val scenes,
so the test set measures both generalisation to new scenes and to the planner's state distribution.

Usage:
    python -m assignment.training.planning.probe \\
        --train planning_eval/probe-train-df \\
        --test planning_eval/probe-test-goalfwd planning_eval/probe-test-dps \\
        --out checkpoints/probe/holding

Reports, per test set: AUROC (95% CI by episode bootstrap) overall and on transition windows, error
rates on the hard subsets (empty hand right after a drop, grasp contact without lift, steady carry,
frames just before a drop), drop/lift detection latency, and false drop alarms per episode. Writes
<out>-<model>.pt for each model, and with --goal-sheet a PNG of predicted labels on subgoal images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRANSITIONS = ('lift', 'regrasp', 'drop', 'placement', 'grasp_failure')
EVENT_WINDOW = 50   # env steps around a transition event that count as "transition" frames
EVENT_WEIGHT = 3.   # training weight of transition frames (they are rare but decide usefulness)
DEBOUNCE = 2        # consecutive frames below threshold before a drop is declared


# ---- data --------------------------------------------------------------------------------------

def load_dir(d):
    d = Path(d)
    files = sorted((d / 'latents').glob('*.npz')) or sorted(d.glob('*.npz'))
    if not files:
        raise FileNotFoundError(f'no .npz episodes under {d} (run evaluate.py --save-latents)')
    eps = []
    for f in files:
        with np.load(f, allow_pickle=False) as a:
            e = {k: a[k] for k in a.files}
        e['name'] = f.stem
        eps.append(e)
    return eps


def window(z, context):
    """(T, d) -> (T, context*d): [z_{k-c+1}, ..., z_k], first frame repeated at the start."""
    if context == 1:
        return z
    pad = np.concatenate([np.repeat(z[:1], context - 1, 0), z])
    return np.concatenate([pad[i:i + len(z)] for i in range(context)], 1)


def near_events(e, types, before, after):
    """(T,) bool: frame step within [event-before, event+after) of an event whose type is in types."""
    st = e['step'][:, None]
    ev = np.array([s for s, t in zip(e['event_step'], e['event_type']) if t in types])
    if ev.size == 0:
        return np.zeros(len(e['step']), bool)
    return ((st >= ev[None] - before) & (st < ev[None] + after)).any(1)


def arrays(eps, label, context):
    X = np.concatenate([window(e['z'].astype(np.float32), context) for e in eps])
    y = np.concatenate([e[label].astype(np.float32) for e in eps])
    ep = np.concatenate([np.full(len(e['step']), i) for i, e in enumerate(eps)])
    w = np.concatenate([np.where(near_events(e, TRANSITIONS, EVENT_WINDOW, EVENT_WINDOW), EVENT_WEIGHT, 1.)
                        for e in eps])
    return X, y, ep, w


# ---- metrics -----------------------------------------------------------------------------------

def auroc(s, y):
    from scipy.stats import rankdata
    y = y.astype(bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float('nan')
    r = rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def boot_auroc(s, y, ep, n=500, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.unique(ep)
    groups = {i: np.flatnonzero(ep == i) for i in ids}
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.choice(ids, len(ids))])
        vals.append(auroc(s[idx], y[idx]))
    return auroc(s, y), *np.nanpercentile(vals, [2.5, 97.5])


def episode_metrics(e, p, thr):
    """Drop/lift detection latency (env steps) and false drop alarms for one episode."""
    hold = p >= thr
    st, truth = e['step'], e['holding'].astype(bool)
    # declared drop: DEBOUNCE consecutive frames below threshold after a frame above it
    declared = []
    run = 0
    for k in range(1, len(p)):
        run = run + 1 if not hold[k] else 0
        if run == DEBOUNCE and hold[k - DEBOUNCE]:
            declared.append(k)
    false_alarms = sum(truth[k] and truth[k - DEBOUNCE + 1] for k in declared)
    drop_lat, lift_lat, missed = [], [], 0
    for s, t in zip(e['event_step'], e['event_type']):
        k0 = np.searchsorted(st, s)
        if t == 'drop':
            hit = [k for k in declared if k >= k0]
            lat = st[hit[0]] - s if hit else None
            if lat is None or lat > 2 * EVENT_WINDOW:
                missed += 1
            else:
                drop_lat.append(lat)
        elif t in ('lift', 'regrasp'):
            after = np.flatnonzero(hold[k0:])
            if after.size:
                lift_lat.append(st[k0 + after[0]] - s)
    return dict(false_alarms=false_alarms, drop_lat=drop_lat, lift_lat=lift_lat, missed=missed,
                drops=int(sum(t == 'drop' for t in e['event_type'])))


def report(name, eps, p, thr, label):
    y = np.concatenate([e[label] for e in eps]).astype(bool)
    ep = np.concatenate([np.full(len(e['step']), i) for i, e in enumerate(eps)])
    trans = np.concatenate([near_events(e, TRANSITIONS, EVENT_WINDOW, EVENT_WINDOW) for e in eps])
    post_drop = np.concatenate([near_events(e, ('drop',), 0, 2 * EVENT_WINDOW) for e in eps]) & ~y
    pre_drop = np.concatenate([near_events(e, ('drop',), 2 * EVENT_WINDOW, 0) for e in eps]) & y
    grasping = np.concatenate([e['contact'] for e in eps]).astype(bool) & ~y
    carry = y & ~trans
    pred = p >= thr
    a, lo, hi = boot_auroc(p, y, ep)
    at, tlo, thi = boot_auroc(p[trans], y[trans], ep[trans]) if trans.any() else (float('nan'),) * 3
    out = dict(frames=int(len(y)), episodes=len(eps), positive_rate=float(y.mean()),
               auroc=[a, lo, hi], auroc_transition=[at, tlo, thi],
               tpr=float(pred[y].mean()), fpr=float(pred[~y].mean()),
               subsets={
                   'empty hand <=100 steps after drop (want: not holding)':
                       [int(post_drop.sum()), float(pred[post_drop].mean()) if post_drop.any() else None],
                   'grasp contact, not lifted (want: not holding)':
                       [int(grasping.sum()), float(pred[grasping].mean()) if grasping.any() else None],
                   'steady carry (want: holding)':
                       [int(carry.sum()), float(pred[carry].mean()) if carry.any() else None],
                   'holding <=100 steps before drop (want: holding)':
                       [int(pre_drop.sum()), float(pred[pre_drop].mean()) if pre_drop.any() else None],
               })
    em = [episode_metrics(e, pe, thr) for e, pe in zip(eps, np.split(p, np.cumsum([len(e['step']) for e in eps])[:-1]))]
    dl = sum((m['drop_lat'] for m in em), [])
    ll = sum((m['lift_lat'] for m in em), [])
    out['episode'] = dict(
        false_drop_alarms_per_episode=float(np.mean([m['false_alarms'] for m in em])),
        drops=int(sum(m['drops'] for m in em)), drops_missed=int(sum(m['missed'] for m in em)),
        drop_latency_steps_median=float(np.median(dl)) if dl else None,
        drop_latency_steps_p90=float(np.percentile(dl, 90)) if dl else None,
        lift_latency_steps_median=float(np.median(ll)) if ll else None)
    print(f'\n  [{name}] {out["episodes"]} episodes, {out["frames"]} frames, holding rate {out["positive_rate"]:.2f}')
    print(f'    AUROC {a:.3f} [{lo:.3f}, {hi:.3f}]   on transition windows {at:.3f} [{tlo:.3f}, {thi:.3f}]')
    print(f'    at threshold {thr:.3f}: TPR {out["tpr"]:.3f}  FPR {out["fpr"]:.3f}')
    for k, (n, r) in out['subsets'].items():
        print(f'    {k:52s} n={n:6d}  predicted-holding rate={"-" if r is None else f"{r:.3f}"}')
    e_ = out['episode']
    print(f'    drops detected {e_["drops"] - e_["drops_missed"]}/{e_["drops"]} '
          f'(latency median {e_["drop_latency_steps_median"]} / p90 {e_["drop_latency_steps_p90"]} env steps), '
          f'false drop alarms {e_["false_drop_alarms_per_episode"]:.2f}/episode, '
          f'lift latency median {e_["lift_latency_steps_median"]}')
    return out


# ---- models ------------------------------------------------------------------------------------

def make_model(kind, dim):
    if kind == 'linear':
        return nn.Linear(dim, 1)
    return nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 1))


class HoldingProbe:
    """Loaded probe: prob(z) for raw latents shaped (context, d) or (n, context, d) (use (n, 1, d) for
    context 1)."""

    def __init__(self, path, device='cpu'):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.cfg = ck['cfg']
        self.model = make_model(self.cfg['model'], len(ck['mean'])).to(device)
        self.model.load_state_dict(ck['state_dict'])
        self.model.eval()
        self.mean = torch.tensor(ck['mean'], device=device)
        self.std = torch.tensor(ck['std'], device=device)
        self.threshold = ck['threshold']
        self.context = self.cfg['context']

    @torch.no_grad()
    def prob(self, z):
        z = torch.as_tensor(z, dtype=torch.float32, device=self.mean.device)
        x = z.reshape(*z.shape[:-2], -1)
        return torch.sigmoid(self.model((x - self.mean) / self.std)).squeeze(-1)


def predict(model, X, mean, std, device):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            x = torch.from_numpy((X[i:i + 8192] - mean) / std).to(device)
            out.append(torch.sigmoid(model(x)).squeeze(-1).cpu().numpy())
    return np.concatenate(out)


def train(kind, X, y, w, Xv, yv, mean, std, device, epochs, seed):
    torch.manual_seed(seed)
    model = make_model(kind, X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_w = (1 - y.mean()) / max(y.mean(), 1e-6)  # balance classes
    Xt = torch.from_numpy((X - mean) / std).to(device)
    yt = torch.from_numpy(y).to(device)
    wt = torch.from_numpy((w * np.where(y > 0, pos_w, 1.)).astype(np.float32)).to(device)
    best, best_state, bad = -1, None, 0
    g = torch.Generator(device='cpu').manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g).to(device)
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]
            loss = (nn.functional.binary_cross_entropy_with_logits(model(Xt[b]).squeeze(-1), yt[b], reduction='none')
                    * wt[b]).sum() / wt[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        va = auroc(predict(model, Xv, mean, std, device), yv)
        if va > best + 1e-4:
            best, best_state, bad = va, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    return model, best


def threshold_at(p, y, how):
    """'youden' (max TPR-FPR) or 'tpr0.99' style (lowest threshold keeping that holding recall)."""
    if how.startswith('tpr'):
        return float(np.quantile(p[y > 0], 1 - float(how[3:])))
    order = np.unique(p)
    cand = order[np.linspace(0, len(order) - 1, min(len(order), 2000)).astype(int)]
    j = [(p[y > 0] >= t).mean() - (p[y == 0] >= t).mean() for t in cand]
    return float(cand[int(np.argmax(j))])


# ---- subgoal sheet -----------------------------------------------------------------------------

def goal_sheet(path, eps, probe_fn, goals_file, n):
    """PNG: one row per scene, its subgoal images with predicted holding prob (green border = holding)."""
    from PIL import Image, ImageDraw
    with np.load(goals_file) as g:
        row = {int(s): i for i, s in enumerate(g['seeds'])}
        frames, counts = g['sub_frames'], g['sub_count']
    rows, seen = [], set()
    for e in eps:
        s = int(e['scene_seed'])
        if 'goals' not in e or s in seen or s not in row:
            continue
        seen.add(s)
        p, thr = probe_fn(e['goals'].astype(np.float32))
        imgs = []
        for j in range(int(counts[row[s]])):
            im = Image.fromarray(frames[row[s], j]).resize((128, 64))
            d = ImageDraw.Draw(im)
            col = (40, 200, 40) if p[j] >= thr else (200, 40, 40)
            d.rectangle((0, 0, 127, 63), outline=col, width=3)
            d.rectangle((2, 2, 60, 13), fill=(0, 0, 0))
            d.text((4, 2), f'{j}:{p[j]:.2f}', fill=col)
            imgs.append(np.asarray(im))
        strip = np.concatenate(imgs, 1)
        label = Image.fromarray(np.zeros((64, 90, 3), np.uint8))
        ImageDraw.Draw(label).text((4, 25), str(s), fill=(255, 255, 255))
        rows.append(np.concatenate([np.asarray(label), strip], 1))
        if len(rows) >= n:
            break
    if not rows:
        print('  (no goal latents in the test sets: run a goal kind with --save-latents for a subgoal sheet)')
        return
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    Image.fromarray(np.concatenate(rows, 0)).save(path)
    print(f'  subgoal sheet ({len(rows)} scenes, green = predicted holding) -> {path}')


def goal_label_check(eps, probe_fn, labels_file, label):
    """Agreement of probe predictions on subgoal latents with the scripted-replay ground truth."""
    from assignment.training.planning.goal_labels import load_goal_labels
    truth = load_goal_labels(labels_file)
    key = 0 if label == 'holding' else 1
    seen, P, Y = set(), [], []
    for e in eps:
        s = int(e['scene_seed'])
        if 'goals' not in e or s in seen or s not in truth:
            continue
        seen.add(s)
        p, thr = probe_fn(e['goals'].astype(np.float32))
        y = truth[s][key].astype(bool)
        if len(y) != len(p):
            continue
        P.append(p >= thr)
        Y.append(y)
    if not P:
        print('  (no subgoal latents in the test sets to check)')
        return None
    P, Y = np.concatenate(P), np.concatenate(Y)
    out = dict(scenes=len(seen), subgoals=int(len(Y)), accuracy=float((P == Y).mean()),
               true_pos=int((P & Y).sum()), false_pos=int((P & ~Y).sum()),
               false_neg=int((~P & Y).sum()), true_neg=int((~P & ~Y).sum()))
    print(f'  subgoals vs ground truth ({out["scenes"]} scenes, {out["subgoals"]} subgoals): '
          f'accuracy {out["accuracy"]:.3f}  TP {out["true_pos"]}  FP {out["false_pos"]}  '
          f'FN {out["false_neg"]}  TN {out["true_neg"]}')
    return out


# ---- main --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', nargs='+', required=True, help='run dirs with latents/*.npz (train scenes)')
    ap.add_argument('--test', nargs='+', required=True, help='run dirs with latents/*.npz (held-out, e.g. planner on val)')
    ap.add_argument('--out', type=Path, required=True, help='output prefix; writes <out>-<model>.pt and <out>-metrics.json')
    ap.add_argument('--label', default='holding', choices=('holding', 'contact'))
    ap.add_argument('--context', type=int, nargs='+', default=[1, 3], help='frames of latent history as input')
    ap.add_argument('--models', nargs='+', default=['linear', 'mlp'], choices=('linear', 'mlp'))
    ap.add_argument('--threshold', default='youden', help="'youden' or e.g. 'tpr0.99' (holding recall on val)")
    ap.add_argument('--val-frac', type=float, default=.15, help='fraction of train scenes for early stopping / threshold')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--goal-sheet', type=int, default=8, help='scenes in the subgoal PNG (0 to skip)')
    ap.add_argument('--goals', type=Path, default=PROJECT_ROOT / 'checkpoints/stack-baseline/goals-every80.npz')
    ap.add_argument('--goal-labels', type=Path,
                    default=PROJECT_ROOT / 'checkpoints/stack-baseline/goal-labels-every80.npz',
                    help='subgoal ground truth (goal_labels.py) to check predictions on subgoal latents')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    train_eps = sum((load_dir(d) for d in args.train), [])
    tests = {Path(d).name: load_dir(d) for d in args.test}
    scenes = sorted({int(e['scene_seed']) for e in train_eps})
    leak = scenes and set(scenes) & {int(e['scene_seed']) for t in tests.values() for e in t}
    if leak:
        print(f'WARNING: {len(leak)} scenes appear in both train and test sets')
    rng = np.random.default_rng(args.seed)
    val_scenes = set(rng.choice(scenes, max(1, int(len(scenes) * args.val_frac)), replace=False).tolist())
    tr = [e for e in train_eps if int(e['scene_seed']) not in val_scenes]
    va = [e for e in train_eps if int(e['scene_seed']) in val_scenes]
    print(f'train {len(tr)} episodes / val {len(va)} episodes ({len(scenes)} scenes), '
          f'test: ' + ', '.join(f'{k}={len(v)}' for k, v in tests.items()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for context in args.context:
        X, y, _, w = arrays(tr, args.label, context)
        Xv, yv, _, _ = arrays(va, args.label, context)
        mean, std = X.mean(0), X.std(0) + 1e-6
        for kind in args.models:
            name = f'{kind}-c{context}'
            model, val_auc = train(kind, X, y, w, Xv, yv, mean, std, args.device, args.epochs, args.seed)
            pv = predict(model, Xv, mean, std, args.device)
            thr = threshold_at(pv, yv, args.threshold)
            print(f'\n=== {name}: val AUROC {val_auc:.3f}, threshold ({args.threshold}) {thr:.3f}')
            m = dict(val_auroc=val_auc, threshold=thr, tests={})
            for tname, teps in tests.items():
                Xt, _, _, _ = arrays(teps, args.label, context)
                m['tests'][tname] = report(tname, teps, predict(model, Xt, mean, std, args.device), thr, args.label)
            metrics[name] = m
            path = Path(f'{args.out}-{name}.pt')
            torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, mean=mean, std=std, threshold=thr,
                            cfg=dict(model=kind, context=context, label=args.label, threshold_rule=args.threshold),
                            metrics=m), path)
            if context == 1:
                def fn(g, model=model, mean=mean, std=std, thr=thr):
                    return predict(model, g, mean, std, args.device), thr
                if args.goal_labels.exists():
                    m['subgoals'] = goal_label_check(sum(tests.values(), []), fn, args.goal_labels, args.label)
                    torch.save({**torch.load(path, weights_only=False), 'metrics': m}, path)
            if args.goal_sheet and context == 1:
                goal_sheet(f'{args.out}-{name}-subgoals.png', sum(tests.values(), []), fn, args.goals,
                           args.goal_sheet)
    Path(f'{args.out}-metrics.json').write_text(json.dumps(metrics, indent=1, default=float))
    print(f'\nsaved {args.out}-*.pt and {args.out}-metrics.json')


if __name__ == '__main__':
    main()
