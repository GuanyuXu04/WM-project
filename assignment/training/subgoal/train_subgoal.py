"""Train the subgoal network (subgoal_net.py): last C latents -> the rule's next subgoal latent g1.

Loss: ||g1_hat - g1||^2 in raw latent space (the planner's distance), mean over the batch. Nothing else:
no second subgoal, no auxiliary heads, no loss weights, no dropout. The same loss in z-scored units (divided
by the per-dimension latent std) is logged next to it. Validation is by scene (index.json `split`, i.e.
labels.gen_split), and best.pt keeps the lowest validation loss (the only regularizer).

Data: one or more subgoal-data-v1 folders written by subgoal/pack.py (rule-labelled rollouts):
  z g1 (F,192) f16, type1 box1 (F,) int8, flags (F,) uint16 (bit0 post-failure, bit1 recovery active,
  bit2 net-driven), episode (F,) int32, index.json episodes [{id, scene_seed, split, start, length}].

Every eval (on val scenes) logs, distances as ||.||^2 / gap2 (gap2 = 39.6, the median squared distance
between consecutive scripted keyframes; the planner counts a subgoal as reached below 0.25):
  loss, loss_z                validation loss (raw, z-scored)
  train_eval_loss, gen_ratio  the same loss on a fixed subset of training frames, val / train
  err1_med/p90, reached_frac  g1 error; share of frames with err1 < 0.25
  nn_err1_med                 nearest-neighbour baseline: g1 of the training frame whose current latent is
                              closest (on --nn-queries val frames; computed once)
  hold_err1_med               baseline g1_hat = current latent (how far the target is)
  tables                      g1 error by blocks to / since the nearest switch of (type1, box1) within the
                              episode ("averaging at switches" check: `next` is the error against the
                              following segment's target), by type1, by flags and by input novelty (nearest
                              training frame distance / gap2).

Outputs in --out: best.pt (lowest val loss; use this one in the planner), final.pt, metrics.json
(best and final reports), train.log (readable), tb/ (tensorboard --logdir OUT/tb), curves.png.

  python -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --out checkpoints/subgoal/g0
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from assignment.training.subgoal.labels import TYPES, gen_split
from assignment.training.subgoal.subgoal_net import SubgoalNet, SubgoalNetConfig, save_subgoal_net
from assignment.training.trainlog import TrainLogger

GAP2_V2 = 39.60417175292969          # median squared consecutive-keyframe distance (generator v2)
REACHED = .25
NOVELTY_EDGES = (.0031, .0225, .0605, .12, .25)
SWITCH_EDGES = (1, 2, 3, 5, 10, 20)  # buckets 1 | 2 | 3 | 4-5 | 6-10 | 11-20 | >20 | none
FLAG_BITS = dict(post_failure=1, recovery=2, net_driven=4)
ARRAYS = ('z', 'g1', 'type1', 'box1', 'flags', 'episode')
WARMUP, WEIGHT_DECAY = 500, 1e-2     # fixed optimizer settings (AdamW, cosine decay after a linear warmup)


# ----------------------------------------------------------------------------------------------- data

def _episode_frames(episodes, n_frames):
    """Per frame: episode index and the frame index of its episode's first frame."""
    episode, first = np.full(n_frames, -1, np.int64), np.zeros(n_frames, np.int64)
    for i, e in enumerate(episodes):
        s, n = int(e['start']), int(e['length'])
        episode[s:s+n], first[s:s+n] = i, s
    if (episode < 0).any():
        raise ValueError(f'{(episode < 0).sum()} frames belong to no episode in index.json')
    return episode, first


def load_dataset(path):
    """subgoal-data-v1 folder -> dict of per-frame arrays (z g1 type1 box1 flags episode first usable),
    the episode list (id scene_seed split start length) and metadata."""
    path = Path(path)
    idx = json.loads((path/'index.json').read_text())
    if idx.get('schema') != 'subgoal-data-v1':
        raise ValueError(f'{path}: expected a subgoal-data-v1 folder (subgoal.pack), got {idx.get("schema")!r}')
    a = {k: np.load(path/f'{k}.npy', mmap_mode='r') for k in ARRAYS}
    n = len(a['z'])
    for k, v in a.items():
        if len(v) != n:
            raise ValueError(f'{path}/{k}.npy has {len(v)} rows, z.npy has {n}')
    episodes = [dict(id=e.get('id', i), scene_seed=int(e['scene_seed']),
                     split=e.get('split') or gen_split(e['scene_seed']), start=int(e['start']), length=int(e['length']))
                for i, e in enumerate(idx['episodes'])]
    episode, first = _episode_frames(episodes, n)
    # episode.npy may hold list positions or episode ids: either way it must be constant per episode.
    stored = np.asarray(a['episode']).astype(np.int64)
    if (stored != stored[first]).any():
        raise ValueError(f'{path}/episode.npy disagrees with the start/length ranges in index.json')
    g1 = np.asarray(a['g1'], np.float16)
    finite = np.isfinite(g1.astype(np.float32)).all(-1)
    return dict(z=np.asarray(a['z'], np.float16), g1=g1, type1=np.asarray(a['type1'], np.int8),
                box1=np.asarray(a['box1'], np.int8), flags=np.asarray(a['flags'], np.uint16), episode=episode,
                first=first, usable=finite, episodes=episodes, encoder=idx.get('encoder'), gap2=idx.get('gap2'),
                skipped_nonfinite=int((~finite).sum()))


def switch_distances(label, episode):
    """Per frame: blocks to the next change of `label` within the episode (1 = last frame before
    the switch; -1 if none) and blocks since the last change (1 = first frame after it; -1 if the
    current segment started with the episode). label: (F,) int64, episode: (F,) int64."""
    n = len(label)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    new_ep = np.r_[True, episode[1:] != episode[:-1]]
    new_seg = new_ep | np.r_[True, label[1:] != label[:-1]]
    seg_start = np.maximum.accumulate(np.where(new_seg, np.arange(n), 0))
    seg_id = np.cumsum(new_seg)-1
    starts = np.flatnonzero(new_seg)
    ends = np.r_[starts[1:], n]                  # first frame after each segment
    seg_end = ends[seg_id]
    ep_last = np.r_[np.flatnonzero(new_ep)[1:], n]
    ep_end = ep_last[np.cumsum(new_ep)-1]
    to_next = np.where(seg_end < ep_end, seg_end-np.arange(n), -1)
    since = np.where(new_ep[seg_start], -1, np.arange(n)-seg_start+1)
    return to_next.astype(np.int64), since.astype(np.int64)


class Data:
    """GPU-resident frames of one or more data folders, split by scene into train / val rows."""

    def __init__(self, paths, context, device, fraction=1., seed=0):
        parts = [load_dataset(p) for p in paths]
        self.parts = [{k: v for k, v in p.items() if not isinstance(v, np.ndarray)} for p in parts]
        offs, eoffs = np.cumsum([0]+[len(p['z']) for p in parts]), np.cumsum([0]+[len(p['episodes']) for p in parts])
        cat = lambda k: np.concatenate([p[k] for p in parts])
        self.episodes = [e for p in parts for e in p['episodes']]
        episode = np.concatenate([p['episode']+eo for p, eo in zip(parts, eoffs)])
        first = np.concatenate([p['first']+o for p, o in zip(parts, offs)])
        usable = cat('usable')
        self.source = np.concatenate([np.full(len(p['z']), i) for i, p in enumerate(parts)])
        val = np.array([e['split'] == 'val' for e in self.episodes])[episode]
        if not val.any():   # tiny sets: hold out the scene with the largest seed
            seeds = np.array([e['scene_seed'] for e in self.episodes])
            val = seeds[episode] == seeds.max()
        rows = np.flatnonzero(usable)
        train_rows, self.val_rows = rows[~val[rows]], rows[val[rows]]
        scene = np.array([e['scene_seed'] for e in self.episodes])[episode]
        train_scenes = np.unique(scene[train_rows])
        self.all_train_scenes = len(train_scenes)
        if fraction < 1:
            pick = np.random.default_rng(seed).permutation(train_scenes)[:max(1, round(fraction*len(train_scenes)))]
            train_rows = train_rows[np.isin(scene[train_rows], pick)]
            train_scenes = np.sort(pick)
        self.train_rows = train_rows
        self.train_scenes, self.val_scenes = len(train_scenes), len(np.unique(scene[self.val_rows]))
        self.episode, self.flags = episode, cat('flags')
        self.type1, self.box1 = cat('type1'), cat('box1')
        label = self.type1.astype(np.int64)*256+self.box1.astype(np.int64)
        self.to_switch, self.since_switch = switch_distances(label, episode)
        nxt = np.arange(len(label))+self.to_switch
        self.next_target = np.where((self.to_switch > 0) & usable[np.minimum(nxt, len(label)-1)], nxt, -1)
        self.device = device
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
        self.z, self.g1, self.first = t(cat('z')), t(cat('g1')), t(first)
        self.back = torch.arange(context-1, -1, -1, device=device)
        self.mean, self.std = self._stats(self.train_rows)
        encoders = {p['encoder'] for p in parts if p['encoder']}
        self.encoder = encoders.pop() if len(encoders) == 1 else (sorted(encoders) if encoders else None)

    def _stats(self, rows, chunk=262144):
        s = torch.zeros(self.z.shape[1], dtype=torch.float64, device=self.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(rows), chunk):
            x = self.z[torch.from_numpy(rows[i:i+chunk]).to(self.device)].double()
            s, s2 = s+x.sum(0), s2+x.square().sum(0)
        mean = s/max(len(rows), 1)
        return mean.float().cpu().numpy(), (s2/max(len(rows), 1)-mean.square()).clamp_min(0).sqrt().float().cpu().numpy()

    def batch(self, rows):
        """rows: (B,) device int64 -> ctx (B, C, D) (earlier frames clamped to the episode start), g1 (B, D)."""
        ctx = self.z[torch.maximum(rows[:, None]-self.back, self.first[rows][:, None])].float()
        return ctx, self.g1[rows].float()


# ----------------------------------------------------------------------------------------------- loss

def subgoal_loss(model, ctx, g1):
    """Mean over the batch of ||g1_hat - g1||^2 (raw latents). Returns (loss, terms) with loss_z, the same
    error in z-scored units."""
    d = model(ctx)-g1
    loss = d.square().sum(-1).mean()
    with torch.no_grad():
        z = (d/model.z_std).square().sum(-1).mean()
    return loss, dict(loss_z=float(z))


@torch.no_grad()
def loss_on(model, data, rows, chunk=16384):
    """Loss and terms on fixed rows."""
    was = model.training
    model.eval()
    total, terms = 0., {}
    for i in range(0, len(rows), chunk):
        r = rows[i:i+chunk]
        loss, t = subgoal_loss(model, *data.batch(r))
        total += float(loss)*len(r)
        for k, v in t.items():
            terms[k] = terms.get(k, 0.)+v*len(r)
    model.train(was)
    return total/len(rows), {k: v/len(rows) for k, v in terms.items()}


# ----------------------------------------------------------------------------------------- diagnostics

def nearest_rows(queries, bank, chunk_q=1024, chunk_b=131072):
    """Index into bank of the nearest row (L2) and the squared distance, for each query row."""
    center = bank[:min(len(bank), 65536)].float().mean(0)   # centring keeps the cdist precise
    best_d = torch.full((len(queries),), float('inf'), device=queries.device)
    best_i = torch.zeros(len(queries), dtype=torch.int64, device=queries.device)
    for i in range(0, len(queries), chunk_q):
        q = queries[i:i+chunk_q].float()-center
        for j in range(0, len(bank), chunk_b):
            d = torch.cdist(q, bank[j:j+chunk_b].float()-center).square()
            v, k = d.min(-1)
            better = v < best_d[i:i+chunk_q]
            best_d[i:i+chunk_q] = torch.where(better, v, best_d[i:i+chunk_q])
            best_i[i:i+chunk_q] = torch.where(better, k+j, best_i[i:i+chunk_q])
    return best_i, best_d


class Baselines:
    """Model-independent references, computed once on a fixed subsample of val frames: the
    nearest-neighbour baseline and the input novelty."""

    def __init__(self, data, gap2, queries=20000, seed=0):
        g = np.random.default_rng(seed+1)
        v = data.val_rows
        self.rows = np.sort(v if len(v) <= queries else g.choice(v, queries, replace=False))
        dev = data.device
        rq, rb = torch.from_numpy(self.rows).to(dev), torch.from_numpy(data.train_rows).to(dev)
        idx, d = nearest_rows(data.z[rq], data.z[rb])
        self.novelty = (d/gap2).cpu().numpy()
        self.nn_err1 = ((data.g1[rb[idx]].float()-data.g1[rq].float()).square().sum(-1)/gap2).cpu().numpy()
        self.bank_size = len(rb)


def _q(x, p):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else None


def _bucket_labels(edges):
    labels, lo = [], 1
    for e in edges:
        labels.append(str(e) if e == lo else f'{lo}-{e}')
        lo = e+1
    return labels+[f'>{edges[-1]}', 'none']


def _bucket(dist, edges):
    """dist >= 1 or -1 (none) -> bucket index (len(edges)+1 = none)."""
    b = np.searchsorted(np.asarray(edges), dist, side='left')
    return np.where(dist < 1, len(edges)+1, b)


@torch.no_grad()
def predict_errors(model, data, rows, gap2, chunk=16384):
    """Per row: g1 error (gap2 units) and the error against the next segment's target (nan if none)."""
    was = model.training
    model.eval()
    e1, en = [], []
    nxt_all = torch.from_numpy(data.next_target).to(data.device)
    for i in range(0, len(rows), chunk):
        r = torch.from_numpy(rows[i:i+chunk]).to(data.device)
        ctx, g1 = data.batch(r)
        p1 = model(ctx)
        e1.append((p1-g1).square().sum(-1)/gap2)
        nxt = nxt_all[r]
        dn = (p1-data.g1[nxt.clamp_min(0)].float()).square().sum(-1)/gap2
        en.append(torch.where(nxt >= 0, dn, torch.full_like(dn, float('nan'))))
    model.train(was)
    cat = lambda x: torch.cat(x).cpu().numpy() if x else np.zeros(0, np.float32)
    return cat(e1), cat(en)


def diagnose(model, data, gap2, base, max_rows=200000, seed=0):
    """Full held-out report (see the module docstring)."""
    rows = data.val_rows
    if len(rows) > max_rows:
        rows = np.sort(np.random.default_rng(seed+2).choice(rows, max_rows, replace=False))
    e1, en = predict_errors(model, data, rows, gap2)
    r = torch.from_numpy(rows).to(data.device)
    hold = ((data.z[r].float()-data.g1[r].float()).square().sum(-1)/gap2).cpu().numpy()
    rep = dict(rows=int(len(rows)), err1_med=_q(e1, 50), err1_p90=_q(e1, 90), err1_mean=float(e1.mean()),
               reached_frac=float((e1 < REACHED).mean()), hold_err1_med=_q(hold, 50))
    flags = data.flags[rows]
    for name, bit in FLAG_BITS.items():
        m = (flags & bit) > 0
        rep[f'err1_{name}_med'] = _q(e1[m], 50)
        rep[f'{name}_frac'] = float(m.mean())
    labels = _bucket_labels(SWITCH_EDGES)
    for key, dist in (('to_switch', data.to_switch[rows]), ('since_switch', data.since_switch[rows])):
        b = _bucket(dist, SWITCH_EDGES)
        rep[f'by_{key}'] = {labels[k]: dict(share=float((b == k).mean()), err1_med=_q(e1[b == k], 50),
                                             err1_mean=float(e1[b == k].mean()), err1_p90=_q(e1[b == k], 90),
                                             **(dict(next_med=_q(en[b == k], 50)) if key == 'to_switch' else {}))
                            for k in range(len(labels)) if (b == k).any()}
    t1 = data.type1[rows]
    rep['by_type1'] = {(TYPES[t] if 0 <= t < len(TYPES) else 'none'): dict(
        share=float((t1 == t).mean()), err1_med=_q(e1[t1 == t], 50), err1_p90=_q(e1[t1 == t], 90))
        for t in np.unique(t1)}
    # Model errors on the baseline subsample (paired with the nearest-neighbour baseline).
    s1, _ = predict_errors(model, data, base.rows, gap2)
    rep.update(nn_err1_med=_q(base.nn_err1, 50), nn_err1_p90=_q(base.nn_err1, 90),
               nn_reached_frac=float((base.nn_err1 < REACHED).mean()), sub_err1_med=_q(s1, 50),
               sub_rows=int(len(base.rows)), nn_bank=int(base.bank_size), novelty_med=_q(base.novelty, 50),
               novelty_p95=_q(base.novelty, 95), novelty_p99=_q(base.novelty, 99))
    edges = np.asarray(NOVELTY_EDGES)
    nb = np.searchsorted(edges, base.novelty, side='right')
    names = [f'<{edges[0]:g}'] + [f'{a:g}-{b:g}' for a, b in zip(edges[:-1], edges[1:])] + [f'>{edges[-1]:g}']
    rep['by_novelty'] = {names[k]: dict(share=float((nb == k).mean()), err1_med=_q(s1[nb == k], 50),
                                        nn_err1_med=_q(base.nn_err1[nb == k], 50))
                         for k in range(len(names)) if (nb == k).any()}
    return rep


def _f(x):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.4f}'


def log_tables(log, rep):
    t = rep['by_to_switch']
    log.info('      g1 error by blocks to switch (median [mean] err1 | next = vs the following target, share): ' +
             ' | '.join(f'{k}: {_f(v["err1_med"])} [{_f(v["err1_mean"])}] next {_f(v.get("next_med"))} '
                        f'({100*v["share"]:.0f}%)' for k, v in t.items()))
    log.info('      g1 error by blocks since switch (median [mean], share): ' +
             ' | '.join(f'{k}: {_f(v["err1_med"])} [{_f(v["err1_mean"])}] ({100*v["share"]:.0f}%)'
                        for k, v in rep['by_since_switch'].items()))
    log.info('      g1 error by type1 (median, p90, share): ' +
             ' | '.join(f'{k} {_f(v["err1_med"])}/{_f(v["err1_p90"])} ({100*v["share"]:.0f}%)'
                        for k, v in rep['by_type1'].items()))
    log.info('      g1 error by flag (median, share): ' +
             ' | '.join(f'{k} {_f(rep[f"err1_{k}_med"])} ({100*rep[f"{k}_frac"]:.0f}%)' for k in FLAG_BITS))
    log.info(f'      g1 error by input novelty (model / nearest-neighbour median, share; novelty median '
             f'{_f(rep["novelty_med"])} p95 {_f(rep["novelty_p95"])} p99 {_f(rep["novelty_p99"])}, '
             f'{rep["sub_rows"]:,} val frames vs {rep["nn_bank"]:,} train frames): ' +
             ' | '.join(f'{k}: {_f(v["err1_med"])} / {_f(v["nn_err1_med"])} ({100*v["share"]:.0f}%)'
                        for k, v in rep['by_novelty'].items()))


def tb_tables(log, step, rep):
    w = getattr(log, 'writers', {}).get('val')
    if w is None:
        return
    for key in ('by_to_switch', 'by_since_switch', 'by_type1', 'by_novelty'):
        for k, v in rep[key].items():
            if v.get('err1_med') is not None:
                w.add_scalar(f'{key[3:]}/{k}', v['err1_med'], step)


# ------------------------------------------------------------------------------------------------ main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True, help='subgoal.pack output folders')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--context', type=int, default=3, help='Input latents (current + C-1 previous blocks)')
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--fraction', type=float, default=1., help='Train on this share of the training scenes')
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--gap2', type=float, default=GAP2_V2, help='Distance unit for the reports')
    p.add_argument('--nn-queries', type=int, default=20000, help='Val frames for the nearest-neighbour baseline')
    p.add_argument('--eval-rows', type=int, default=200000, help='Val frames for the full diagnostics')
    p.add_argument('--loss-rows', type=int, default=65536, help='Fixed val / train frames for the eval losses')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device, gap2 = args.device, args.gap2
    log = TrainLogger(args.out, args.steps)
    log.info('train_subgoal ' + ' '.join(f'--{k.replace("_", "-")} ' + (' '.join(map(str, v)) if isinstance(v, list) else str(v))
                                         for k, v in vars(args).items() if v not in (None, [])))
    data = Data(args.data, args.context, device, args.fraction, args.seed)
    counts = np.bincount(data.source[data.train_rows], minlength=len(args.data))
    for i, (path, part) in enumerate(zip(args.data, data.parts)):
        extra = ''
        if part.get('gap2') and abs(float(part['gap2'])-gap2) > 1e-3*gap2:
            extra += f', its own gap2 {float(part["gap2"]):.2f} (reports use {gap2:.2f})'
        if part['skipped_nonfinite']:
            extra += f', {part["skipped_nonfinite"]:,} frames with non-finite g1 skipped'
        log.info(f'data {i}: {path} ({len(part["episodes"]):,} episodes, {counts[i]:,} train frames{extra})')
    if not len(data.train_rows) or not len(data.val_rows):
        raise SystemExit(f'need train and val frames, got {len(data.train_rows)} / {len(data.val_rows)}')
    log.info(f'train frames {len(data.train_rows):,} ({data.train_scenes} of {data.all_train_scenes} scenes, '
             f'fraction {args.fraction:g}) | val frames {len(data.val_rows):,} ({data.val_scenes} scenes) | '
             f'gap2 {gap2:.2f}')
    cfg = SubgoalNetConfig(latent_dim=data.z.shape[1], context=args.context, width=args.width, depth=args.depth)
    model = SubgoalNet(cfg).to(device)
    model.set_normalization(data.mean, data.std)
    log.info(f'model: context {cfg.context}, width {cfg.width}, depth {cfg.depth}, '
             f'{sum(p.numel() for p in model.parameters())/1e6:.1f} M parameters')
    base = Baselines(data, gap2, args.nn_queries, args.seed)
    log.info(f'baselines on {len(base.rows):,} val frames: nearest neighbour (of {base.bank_size:,} train frames) '
             f'err1 median {np.median(base.nn_err1):.4f}, novelty median {np.median(base.novelty):.4f}')
    opt = torch.optim.AdamW(model.parameters(), args.lr, betas=(.9, .95), weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/WARMUP)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    g = np.random.default_rng(args.seed+3)
    pick_rows = lambda r: torch.from_numpy(np.sort(r if len(r) <= args.loss_rows else
                                                   g.choice(r, args.loss_rows, replace=False))).to(device)
    val_rows, train_eval_rows = pick_rows(data.val_rows), pick_rows(data.train_rows)
    info = dict(args={k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items()},
                gap2=gap2, types=list(TYPES), encoder=data.encoder, world_model=data.encoder,
                data=[str(d) for d in args.data], train_frames=int(len(data.train_rows)),
                val_frames=int(len(data.val_rows)), train_scenes=int(data.train_scenes),
                val_scenes=int(data.val_scenes))
    gen = torch.Generator(device).manual_seed(args.seed)
    train_rows = torch.from_numpy(data.train_rows).to(device)
    best, best_step, best_report = float('inf'), 0, None
    running = []
    for step in range(1, args.steps+1):
        pick = torch.randint(len(train_rows), (args.batch,), device=device, generator=gen)
        loss, terms = subgoal_loss(model, *data.batch(train_rows[pick]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step()
        sched.step()
        running.append(dict(loss=float(loss), grad=grad, **terms))
        if step % args.log_every == 0 or step == args.steps:
            mean = {k: float(np.mean([r[k] for r in running])) for k in running[0]}
            running = []
            log.train(step, loss=mean.pop('loss'), lr=sched.get_last_lr()[0], grad=mean.pop('grad'), **mean)
        if step % args.eval_every == 0 or step == args.steps:
            vloss, vterms = loss_on(model, data, val_rows)
            tloss, _ = loss_on(model, data, train_eval_rows)
            rep = diagnose(model, data, gap2, base, args.eval_rows, args.seed)
            sw = rep['by_to_switch'].get('1', {})
            log.val(step, loss=vloss, loss_z=vterms['loss_z'], train_eval_loss=tloss, gen_ratio=vloss/max(tloss, 1e-12),
                    err1_med=rep['err1_med'], err1_p90=rep['err1_p90'], reached_frac=rep['reached_frac'],
                    switch1_err1_med=sw.get('err1_med'), nn_err1_med=rep['nn_err1_med'])
            log_tables(log, rep)
            tb_tables(log, step, rep)
            if vloss < best:
                best, best_step = vloss, step
                best_report = dict(rep, step=step, val_loss=vloss, train_loss=tloss, val_loss_z=vterms['loss_z'])
                save_subgoal_net(args.out/'best.pt', model, dict(info, step=step, eval=best_report))
                log.info(f'      new best val loss {vloss:.4f} at step {step} -> {args.out/"best.pt"}')
    final_report = dict(rep, step=step, val_loss=vloss, train_loss=tloss)
    save_subgoal_net(args.out/'final.pt', model, dict(info, step=step, eval=final_report))
    (args.out/'metrics.json').write_text(json.dumps(dict(best=best_report, final=final_report, info=info), indent=1))
    log.info(f'best val loss {best:.4f} at step {best_step} (best.pt); final step {step} val loss {vloss:.4f} (final.pt)')
    log.info(f'best checkpoint: err1 median {_f(best_report["err1_med"])} p90 {_f(best_report["err1_p90"])}, '
             f'reached {100*best_report["reached_frac"]:.1f}%, nearest-neighbour err1 median '
             f'{_f(best_report["nn_err1_med"])} (model on the same frames {_f(best_report["sub_err1_med"])}), '
             f'hold (current latent) {_f(best_report["hold_err1_med"])}, '
             f'val / train loss {best_report["val_loss"]/best_report["train_loss"]:.2f}')
    log_tables(log, best_report)
    log.close()
    return best_report, final_report


if __name__ == '__main__':
    main()
