"""Train the keyframe subgoal generator on a render_encode dataset and report offline metrics.

Validation is by scene (labels.gen_split). Metrics, all in deployment mode (argmax type):
  type_acc            next-keyframe type accuracy (also on post-failure frames)
  gap                 ||g_hat - g||^2 / median consecutive-keyframe gap^2  (planner reaches at < tau=0.25)
  gap_tf              same with the true type teacher-forced (isolates the regression error)
  gap_hold            baseline: g_hat = current latent (how far the target actually is)
  retrieval           g_hat is closer to the true next keyframe than to the previous and the following one
  nn                  distance from g_hat to the nearest training keyframe / gap^2 (on-manifold check),
                      next to nn_true for the true keyframe (inherent novelty of val scenes)
  flicker             predicted type changes while the true next keyframe stays the same, per frame
  tau_err             median |tau_hat - tau| in blocks
Validation loss: the training loss on held-out scenes (dropout off), for the train/val curves.

Several datasets: --data A B --weights 1 2 (sampling weight per dataset; default proportional to
size). Finetune: --init checkpoints/keyframe/generator-v3/generator.pt (keeps its architecture,
input normalization, kept types and gap2).
Offline check of an existing generator on other data (no training): --init G --eval-only --data D
--out DIR writes DIR/metrics.json and DIR/train.log with the same held-out metrics (val scenes of D).
Logs: OUT/train.log (readable), OUT/tb (tensorboard --logdir OUT/tb), OUT/curves.png.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from assignment.training.subgoal.generator import GeneratorConfig, SubgoalGenerator, load_generator, save_generator
from assignment.training.subgoal.labels import FAILED_ATTEMPT, POST_FAILURE, TYPES
from assignment.training.trainlog import TrainLogger

ARRAYS = ('z', 'kf_type', 'kf_object', 'kf_flags', 'kf_episode', 'kf_step', 'kf_z')


def load_datasets(paths):
    """Concatenate render_encode-format datasets: (merged index, arrays, source id per episode)."""
    index, arrays, source = dict(episodes=[]), {k: [] for k in ARRAYS}, []
    frames = keyframes = episodes = 0
    for i, path in enumerate(paths):
        path = Path(path)
        idx = json.loads((path/'index.json').read_text())
        for e in idx['episodes']:
            index['episodes'].append(dict(e, start=e['start']+frames, kf_start=e.get('kf_start', 0)+keyframes))
            source.append(i)
        for k in ARRAYS:
            a = np.load(path/f'{k}.npy')
            arrays[k].append(a+episodes if k == 'kf_episode' else a)
        frames += len(arrays['z'][-1])
        keyframes += len(arrays['kf_type'][-1])
        episodes += len(idx['episodes'])
    return index, {k: np.concatenate(v) for k, v in arrays.items()}, np.array(source)


class Data:
    """GPU-resident training data. Keyframe targets are re-derived for the kept keyframe types
    (dropping types is a relabeling: frames then target the next *kept* keyframe), so no data
    re-collection is needed. next1/next2: the next and the following kept keyframe of the episode."""

    def __init__(self, paths, context, device, exclude=(), kept_types=None):
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        self.index, arrays, self.episode_source = load_datasets(paths)
        load = arrays.__getitem__
        self.device = device
        z = load('z')
        F_ = len(z)
        first, val, episode = np.zeros(F_, np.int64), np.zeros(F_, bool), np.zeros(F_, np.int64)
        for i, e in enumerate(self.index['episodes']):
            s, n = e['start'], e['length']
            first[s:s+n], val[s:s+n], episode[s:s+n] = s, e['gen_split'] == 'val', i
        if not val.any():  # tiny pilot sets: hold out the last scene
            seeds = np.array([e['scene_seed'] for e in self.index['episodes']])
            val = seeds[episode] == seeds.max()
        kept_ids = [TYPES.index(t) for t in (kept_types or TYPES)]
        kf_type_all = load('kf_type')
        kept = np.flatnonzero(np.isin(kf_type_all, kept_ids))
        kf_type, kf_object, kf_flags = kf_type_all[kept], load('kf_object')[kept], load('kf_flags')[kept]
        kf_episode, kf_step = load('kf_episode')[kept], load('kf_step')[kept]
        kz = load('kf_z')[kept].astype(np.float32)
        K = len(kept)
        # Next and following kept keyframe of each frame (same episode, strictly later observation).
        step = 5*(np.arange(F_)-first)
        n1 = np.searchsorted(kf_episode.astype(np.int64)*10**7+kf_step, episode*10**7+step, side='right')
        ok1 = (n1 < K) & (kf_episode[np.minimum(n1, K-1)] == episode)
        ok2 = ok1 & (n1+1 < K) & (kf_episode[np.minimum(n1+1, K-1)] == episode)
        next1, next2 = np.where(ok1, n1, -1), np.where(ok2, n1+1, -1)
        tau1 = np.where(ok1, (kf_step[np.minimum(n1, K-1)]-step)/5, 0.).astype(np.float32)
        tau2 = np.where(ok2, (kf_step[np.minimum(n1+1, K-1)]-step)/5, 0.).astype(np.float32)
        keep = np.array([not any(x in e['condition'] for x in exclude) for e in self.index['episodes']])
        rows = np.flatnonzero(ok1 & keep[episode])
        self.train_rows, self.val_rows = rows[~val[rows]], rows[val[rows]]
        self.train_source = self.episode_source[episode[self.train_rows]]
        kf_val = val[np.array([self.index['episodes'][e]['start'] for e in kf_episode])] if K else np.zeros(0, bool)
        self.kf_train = np.flatnonzero(~kf_val)
        same = (kf_episode[1:] == kf_episode[:-1]) & ~kf_val[1:]
        self.gap2 = float(np.median(np.square(kz[1:]-kz[:-1]).sum(-1)[same]))
        t = lambda x, dtype=None: torch.from_numpy(np.ascontiguousarray(x)).to(device, dtype)
        self.z, self.kf_z = t(z), t(kz)
        self.first = t(first)
        self.next1, self.next2 = t(next1.astype(np.int64)), t(next2.astype(np.int64))
        self.tau1, self.tau2 = t(tau1), t(tau2)
        self.kf_type, self.kf_object = t(kf_type.astype(np.int64)), t(kf_object.astype(np.int64))
        self.kf_flags, self.kf_episode = t(kf_flags.astype(np.int64)), t(kf_episode.astype(np.int64))
        self.back = torch.arange(context-1, -1, -1, device=device)
        self.kept_types = [TYPES[i] for i in kept_ids]
        z_train = z[self.train_rows].astype(np.float32)
        self.mean, self.std = z_train.mean(0), z_train.std(0)

    def batch(self, rows):
        ctx = self.z[torch.maximum(rows[:, None]-self.back, self.first[rows][:, None])].float()
        kf, kf2 = self.next1[rows], self.next2[rows]
        k2 = kf2.clamp_min(0)
        return dict(ctx=ctx, kf=kf, goal=self.kf_z[kf], type=self.kf_type[kf], object=self.kf_object[kf],
                    tau=self.tau1[rows], flags=self.kf_flags[kf],
                    valid2=(kf2 >= 0).float(), goal2=self.kf_z[k2], type2=self.kf_type[k2], tau2=self.tau2[rows])


def loss_fn(model, b, gap2, failed_weight=.5):
    two = model.cfg.heads == 2
    out = model(b['ctx'], b['type'], b['type2'] if two else None)
    w = torch.where((b['flags'] & FAILED_ATTEMPT) > 0, failed_weight, 1.)
    terms = dict(type=F.cross_entropy(out['type_logits'], b['type'], reduction='none'),
                 object=.2*F.cross_entropy(out['object_logits'], b['object'].clamp_min(0), reduction='none'),
                 tau=.5*(out['log_tau']-torch.log1p(b['tau'])).square(),
                 goal=(out['goal']-b['goal']).square().sum(-1)/gap2)
    if two:
        v = b['valid2']
        terms.update(type2=v*F.cross_entropy(out['type2_logits'], b['type2'], reduction='none'),
                     tau2=.5*v*(out['log_tau2']-torch.log1p(b['tau2'])).square(),
                     goal2=v*(out['goal2']-b['goal2']).square().sum(-1)/gap2)
    total = sum((v*w).sum() for v in terms.values())/w.sum()
    return total, {k: float(v.detach().mean()) for k, v in terms.items()}


@torch.no_grad()
def evaluate(model, data, bank_size=50000):
    model.eval()
    rows = torch.from_numpy(data.val_rows).to(data.device)
    bank = data.kf_z[torch.from_numpy(data.kf_train[:: max(1, len(data.kf_train)//bank_size)]).to(data.device)]
    acc = []
    for i in range(0, len(rows), 16384):
        b = data.batch(rows[i:i+16384])
        out = model(b['ctx'])
        tf = model(b['ctx'], b['type'])
        kf, ep = b['kf'], data.kf_episode[b['kf']]
        d = lambda x, y: (x-y).square().sum(-1)
        prev = torch.where((kf > 0) & (data.kf_episode[(kf-1).clamp_min(0)] == ep), kf-1, -1)
        nxt = torch.where((kf+1 < len(data.kf_z)) & (data.kf_episode[(kf+1).clamp_max(len(data.kf_z)-1)] == ep), kf+1, -1)
        d_true = d(out['goal'], b['goal'])
        inf = torch.full_like(d_true, float('inf'))
        d_prev = torch.where(prev >= 0, d(out['goal'], data.kf_z[prev.clamp_min(0)]), inf)
        d_next = torch.where(nxt >= 0, d(out['goal'], data.kf_z[nxt.clamp_min(0)]), inf)
        acc.append(dict(
            correct=(out['type'] == b['type']).float(), post=((b['flags'] & POST_FAILURE) > 0).float(),
            gap=d_true/data.gap2, gap_tf=d(tf['goal'], b['goal'])/data.gap2,
            gap_hold=d(b['ctx'][:, -1], b['goal'])/data.gap2,
            retrieval=(d_true < torch.minimum(d_prev, d_next)).float(),
            nn=torch.cdist(out['goal'], bank).min(-1).values.square()/data.gap2,
            nn_true=torch.cdist(b['goal'], bank).min(-1).values.square()/data.gap2,
            tau_err=((out['log_tau'].exp()-1)-b['tau']).abs(), pred_type=out['type'].float(), kf=kf.float(),
            true_type=b['type'].float(), valid2=b['valid2'],
            **(dict(correct2=(out['type2'] == b['type2']).float(), gap2=d(out['goal2'], b['goal2'])/data.gap2)
               if model.cfg.heads == 2 else {})))
    a = {k: torch.cat([x[k] for x in acc]).cpu().numpy() for k in acc[0]}
    post = a['post'] > 0
    rows_np = data.val_rows
    same_ep_next = np.r_[rows_np[1:] == rows_np[:-1]+1, False]
    changed = same_ep_next & np.r_[a['pred_type'][1:] != a['pred_type'][:-1], False]
    true_same = same_ep_next & np.r_[a['kf'][1:] == a['kf'][:-1], False]
    med = lambda x: float(np.median(x)) if len(x) else None
    report = dict(
        type_acc=float(a['correct'].mean()), type_acc_post=float(a['correct'][post].mean()) if post.any() else None,
        gap_med=med(a['gap']), gap_p90=float(np.percentile(a['gap'], 90)), gap_post_med=med(a['gap'][post]),
        gap_tf_med=med(a['gap_tf']), gap_hold_med=med(a['gap_hold']),
        reached_frac=float((a['gap'] < .25).mean()),
        retrieval=float(a['retrieval'].mean()), nn_med=med(a['nn']), nn_true_med=med(a['nn_true']),
        flicker=float((changed & true_same).sum()/max(1, true_same.sum())), tau_err_med=med(a['tau_err']),
        **(dict(type2_acc=float(a['correct2'][a['valid2'] > 0].mean()),
                gap2_med=med(a['gap2'][a['valid2'] > 0])) if 'correct2' in a else {}),
        per_type_acc={TYPES[t]: float(a['correct'][a['true_type'] == t].mean())
                      for t in range(len(TYPES)) if (a['true_type'] == t).any()},
        per_type_gap={TYPES[t]: med(a['gap'][a['true_type'] == t])
                      for t in range(len(TYPES)) if (a['true_type'] == t).any()})
    model.train()
    return report


@torch.no_grad()
def val_loss(model, data, failed_weight, rows=65536, seed=1234):
    """Training loss on a fixed subset of held-out-scene frames (dropout off)."""
    model.eval()
    g = np.random.default_rng(seed)
    pick = data.val_rows if len(data.val_rows) <= rows else g.choice(data.val_rows, rows, replace=False)
    pick = torch.from_numpy(np.sort(pick)).to(data.device)
    total, terms, n = 0., {}, 0
    for i in range(0, len(pick), 16384):
        r = pick[i:i+16384]
        loss, t = loss_fn(model, data.batch(r), data.gap2, failed_weight)
        total += float(loss)*len(r)
        for k, v in t.items():
            terms[k] = terms.get(k, 0.)+v*len(r)
        n += len(r)
    model.train()
    return total/n, {k: v/n for k, v in terms.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True, help='One or more render_encode datasets')
    p.add_argument('--weights', type=float, nargs='*', default=None,
                   help='Sampling weight per --data dataset (default: proportional to its frames)')
    p.add_argument('--init', type=Path, default=None, help='Finetune from this generator.pt')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--context', type=int, default=3)
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--dropout', type=float, default=.1)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--failed-weight', type=float, default=.5,
                   help='Loss weight of targets in failed attempts (e.g. re-approaching an ungraspable box)')
    p.add_argument('--drop', nargs='*', default=[], choices=TYPES,
                   help='Keyframe types to drop (frames then target the next kept keyframe; no new data needed)')
    p.add_argument('--heads', type=int, default=1, choices=(1, 2),
                   help='2: also predict the keyframe after the next one (forward scoring over two subgoals)')
    p.add_argument('--exclude', nargs='*', default=[],
                   help='Skip episodes whose condition contains any of these strings (e.g. shuffled_order)')
    p.add_argument('--world-model', default='checkpoints/stack-baseline/smwm-c3.pt',
                   help='Encoder the dataset latents came from (recorded in the checkpoint)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eval-only', action='store_true',
                   help='With --init: only report the held-out metrics of that generator on --data (no training)')
    args = p.parse_args()
    if args.eval_only and not args.init:
        raise SystemExit('--eval-only needs --init')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    log = TrainLogger(args.out, args.steps, tensorboard=not args.eval_only)
    init = None
    if args.init:
        init, init_info = load_generator(args.init, device)
        kept = list(init.cfg.kept_types or TYPES)
        log.info(f'finetuning {args.init} (kept types {kept}, context {init.cfg.context}, heads {init.cfg.heads})')
    else:
        kept = [t for t in TYPES if t not in args.drop]
    context = init.cfg.context if init else args.context
    data = Data(args.data, context, device, args.exclude, kept)
    if init:
        model = init.train()
        data.gap2 = float(init_info['gap2'])   # keep the planner's distance unit
    else:
        cfg = GeneratorConfig(context=context, width=args.width, depth=args.depth, dropout=args.dropout,
                              latent_dim=data.z.shape[1], heads=args.heads, kept_types=tuple(kept))
        model = SubgoalGenerator(cfg).to(device)
        model.set_normalization(data.mean, data.std)
    opt = torch.optim.AdamW(model.parameters(), args.lr, betas=(.9, .95), weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    info = dict(args={k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items()},
                world_model=args.world_model, gap2=data.gap2, types=list(TYPES),
                train_frames=len(data.train_rows), val_frames=len(data.val_rows))
    counts = np.bincount(data.train_source, minlength=len(args.data))
    for i, path in enumerate(args.data):
        log.info(f'data {i}: {path}  ({counts[i]:,} train frames)')
    log.info(f'train frames {len(data.train_rows):,} | val frames {len(data.val_rows):,} | '
             f'gap2 {data.gap2:.2f} | kept types {", ".join(kept)}')
    if args.eval_only:
        report = evaluate(model, data)
        (args.out/'metrics.json').write_text(json.dumps(dict(report, generator=str(args.init),
                                                             data=[str(d) for d in args.data]), indent=1))
        log_report(log, f'held-out metrics of {args.init}:', report)
        log.close()
        return
    gen = torch.Generator(device).manual_seed(args.seed)
    train_rows = torch.from_numpy(data.train_rows).to(device)
    row_weights = None
    if args.weights:
        if len(args.weights) != len(args.data):
            raise SystemExit('--weights needs one value per --data dataset')
        w = np.asarray(args.weights, np.float64)[data.train_source]/np.maximum(counts[data.train_source], 1)
        row_weights = torch.from_numpy(w/w.sum()).to(device, torch.float32)
        log.info('sampling share per dataset: ' + ', '.join(f'{i}: {x:.0%}' for i, x in
                                                              enumerate(np.asarray(args.weights)/sum(args.weights))))
    running = []
    for step in range(1, args.steps+1):
        if row_weights is None:
            pick = torch.randint(len(train_rows), (args.batch,), device=device, generator=gen)
        else:
            pick = torch.multinomial(row_weights, args.batch, replacement=True, generator=gen)
        loss, terms = loss_fn(model, data.batch(train_rows[pick]), data.gap2, args.failed_weight)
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
            vloss, vterms = val_loss(model, data, args.failed_weight)
            r = evaluate(model, data)
            log.val(step, loss=vloss, **vterms, type_acc=r['type_acc'], type_acc_post=r['type_acc_post'],
                    goal_err_med=r['gap_med'], goal_err_post_med=r['gap_post_med'], retrieval=r['retrieval'],
                    flicker=r['flicker'], **({'type2_acc': r['type2_acc']} if 'type2_acc' in r else {}))
    report = evaluate(model, data)
    save_generator(args.out/'generator.pt', model, dict(info, eval=report))
    (args.out/'metrics.json').write_text(json.dumps(report, indent=1))
    log_report(log, 'final held-out metrics:', report)
    log.close()


def log_report(log, title, report):
    log.info(title)
    for k, v in report.items():
        if isinstance(v, dict):
            log.info(f'  {k}: ' + ', '.join(f'{t} {x:.3f}' for t, x in v.items() if x is not None))
        else:
            log.info(f'  {k}: {v:.4f}' if isinstance(v, float) else f'  {k}: {v}')


if __name__ == '__main__':
    main()
