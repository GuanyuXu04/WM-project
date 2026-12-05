"""Train the diffusion-forcing latent policy with goal conditioning and/or failure-injected data.

Same model and recipe as Stage 3 (`train_policy.py`), plus:
  * goal conditioning (--goal-dim 192, default; 0 = the original unconditioned model): hindsight goal =
    the latent of the same episode Delta ~ U{--goal-offset} blocks after the anchor (clamped to the
    episode's last agent frame), z-scored like the observation, dropped with probability --goal-drop
    (learned null token), so one checkpoint samples both with and without a goal;
  * several data sources, mixed with fixed per-batch shares (--bc-weight / --kf-weights):
      --cache/--latents    the course BC dataset (derived/jepa-cache-4cube-20k + latents-smwm-c3), episodes
                           with noise sigma <= --max-sigma, executed-action labels (the original recipe)
      --kf-data            render_encode latent datasets with policy_targets (clean scripted labels,
                           intervened attempts masked), validated on held-out generator-split scenes
Normalization (latent and action mean/std) is taken from --stats-from (default: the course policy), so
every run shares it and the planners' world model sees the same action scale.

Logs: OUT/train.log (readable), OUT/tb (tensorboard --logdir OUT/tb), OUT/curves.png.
Validation, on held-out episodes of each source with a fixed batch and fixed noise:
  loss               the training loss (same goal dropout), comparable with the train curve
  loss_cond          every goal kept; loss_uncond: every goal dropped (the gap = how much the goal helps)
  mse_first/all_*    action MSE of 10-step samples (first block / all 16), with and without the goal
  *_post             the same on post-failure frames of failure-injected data

  python -m assignment.training.training.train_policy_gc --out checkpoints/policy/p-goal \
    --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3
"""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.trainlog import TrainLogger
from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import DFPolicy, PolicyConfig, episode_limits, load_policy, save_policy


class Source:
    """One dataset resident on the GPU: raw latents, normalized action blocks, per-frame episode bounds.

    first[f]: the episode's first frame; last[f]: its last agent frame (anchor limit, also the latest goal);
    valid[f]: the block after frame f has a usable label."""

    def __init__(self, name, z, actions, valid, first, last, train_anchors, val_anchors, post=None, device='cuda'):
        t = lambda x, dtype=None: torch.from_numpy(np.ascontiguousarray(x)).to(device, dtype)
        self.name, self.device = name, device
        self.z = t(z)
        self.actions = t(actions, amp_dtype())
        self.valid, self.first, self.last = t(valid), t(first), t(last)
        self.train, self.val = t(train_anchors), t(val_anchors)
        self.post = t(post) if post is not None else None

    def batch(self, anchors, ctx_len, horizon, offsets, z_mean, z_std, generator):
        back = torch.arange(ctx_len-1, -1, -1, device=self.device)
        ctx = torch.maximum(anchors[:, None]-back, self.first[anchors][:, None])
        steps = anchors[:, None]+torch.arange(horizon, device=self.device)
        last = self.last[anchors][:, None]
        mask = (steps < last) & self.valid[torch.minimum(steps, last-1)]
        steps = torch.minimum(steps, last-1)
        lo, hi = offsets
        delta = torch.randint(lo, hi+1, (len(anchors),), device=self.device, generator=generator)
        goal = torch.minimum(anchors+delta, self.last[anchors])
        norm = lambda z: (z.float()-z_mean)/z_std
        return norm(self.z[ctx]), self.actions[steps].float(), mask.float(), norm(self.z[goal])


def bc_source(cache, latents, max_sigma, a_mean, a_std, device):
    """Course BC data: the original Stage-3 anchors (episodes with sigma <= max_sigma)."""
    cache, latents = Path(cache), Path(latents)
    index = json.loads((cache/'index.json').read_text())
    stats = json.loads((latents/'latents.json').read_text())
    total, dim = index['frames'], stats['dim']
    keep = [(e, n) for e, n in zip(index['episodes'], episode_limits(index))
            if n > 0 and (max_sigma is None or (e['sigma'] or 0.) <= max_sigma) and e['split'] in ('train', 'val')]
    rows = np.concatenate([np.arange(e['start'], e['start']+e['length']) for e, _ in keep])
    z_all = np.memmap(latents/'latents.f16', np.float16, 'r', shape=(total, dim))
    a_all = np.memmap(cache/'actions.f32', np.float32, 'r', shape=(total, STRIDE*25))
    z = np.empty((len(rows), dim), np.float16)
    actions = np.empty((len(rows), STRIDE*25), np.float32)
    for i in range(0, len(rows), 1 << 20):
        r = rows[i:i+(1 << 20)]
        z[i:i+len(r)] = z_all[r]
        actions[i:i+len(r)] = (a_all[r]-a_mean)/a_std
    first, last = np.zeros(len(rows), np.int64), np.zeros(len(rows), np.int64)
    train, val, s = [], [], 0
    for e, n in keep:
        first[s:s+e['length']], last[s:s+e['length']] = s, s+n
        (train if e['split'] == 'train' else val).append(np.arange(s, s+n))
        s += e['length']
    valid = np.ones(len(rows), bool)
    return Source('bc', z, actions, valid, first, last, np.concatenate(train), np.concatenate(val), device=device), \
        dict(episodes=len(keep), frames=len(rows), latents_stats=stats)


def kf_source(name, path, a_mean, a_std, device, exclude=()):
    """render_encode dataset with policy_targets: clean labels, masks, generator-split validation.
    exclude: skip episodes whose condition contains any of these strings (no train or val anchors)."""
    path = Path(path)
    index = json.loads((path/'index.json').read_text())
    missing = [f for f in ('clean_actions.npy', 'action_mask.npy', 'post_failure.npy') if not (path/f).exists()]
    if missing:
        raise SystemExit(f'{path} lacks {missing}: run python -m assignment.training.subgoal.policy_targets --data {path}')
    z = np.load(path/'z.npy')
    actions = (np.load(path/'clean_actions.npy')-a_mean)/a_std
    valid, post = np.load(path/'action_mask.npy'), np.load(path/'post_failure.npy')
    first, last = np.zeros(len(z), np.int64), np.zeros(len(z), np.int64)
    train, val = [], []
    held_out = {e['scene_seed'] for e in index['episodes'] if e['gen_split'] == 'val'}
    if not held_out:   # tiny pilot sets: hold out the last scene
        held_out = {max(e['scene_seed'] for e in index['episodes'])}
    kept = 0
    for e in index['episodes']:
        if any(x in e['condition'] for x in exclude):
            continue
        kept += 1
        s, n = e['start'], e['length']
        agent = min(int(e['control_steps'])//STRIDE, n-1)
        first[s:s+n], last[s:s+n] = s, s+agent
        anchors = s+np.flatnonzero(valid[s:s+agent])
        (val if e['scene_seed'] in held_out else train).append(anchors)
    return Source(name, z, actions.astype(np.float32), valid, first, last, np.concatenate(train),
                  np.concatenate(val), post, device), dict(episodes=kept, excluded=len(index['episodes'])-kept,
                                                           frames=len(z))


@torch.no_grad()
def evaluate(model, sources, args, z_mean, z_std, n=2048, seed=1234):
    """Per-source val loss (training-style, cond, uncond) and sampled action MSE, fixed batch and noise."""
    dtype = amp_dtype(training=True)
    out, losses = {}, []
    for src in sources:
        g = torch.Generator(src.device).manual_seed(seed)
        anchors = src.val[torch.randint(len(src.val), (n,), device=src.device, generator=g)]
        ctx, actions, mask, goal = src.batch(anchors, args.context, args.horizon, args.goal_offset, z_mean, z_std, g)
        keep_train = torch.rand(n, device=src.device, generator=g) >= args.goal_drop
        variants = dict(loss=keep_train) if args.goal_dim else dict(loss=None)
        if args.goal_dim:
            variants.update(loss_cond=torch.ones(n, dtype=torch.bool, device=src.device),
                            loss_uncond=torch.zeros(n, dtype=torch.bool, device=src.device))
        for key, keep in variants.items():
            g_loss = torch.Generator(src.device).manual_seed(seed+1)   # same flow noise for every variant
            with autocast(dtype):
                if keep is None:
                    v = float(model.loss(ctx, actions, mask, g_loss))
                else:
                    v = float(model.loss(ctx, actions, mask, g_loss, goal, keep))
            out[f'{key}_{src.name}'] = v
            if key == 'loss':
                losses.append(v)
        for tag, use_goal in (('cond', True), ('uncond', False)) if args.goal_dim else (('uncond', False),):
            g_s = torch.Generator(src.device).manual_seed(seed+2)
            with autocast(dtype):
                pred = model.sample(ctx, args.horizon, 10, 0, g_s, goal=goal if use_goal else None).float()
            err = (pred-actions).square().mean(-1)
            out[f'mse_first_{tag}_{src.name}'] = float((err[:, 0]*mask[:, 0]).sum()/mask[:, 0].sum().clamp(min=1))
            out[f'mse_all_{tag}_{src.name}'] = float((err*mask).sum()/mask.sum().clamp(min=1))
            if src.post is not None:
                post = src.post[anchors].float()[:, None]*mask
                out[f'mse_all_{tag}_{src.name}_post'] = float((err*post).sum()/post.sum().clamp(min=1))
    return float(np.mean(losses)), out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=None, help='Course BC cache (derived/jepa-cache-4cube-20k)')
    p.add_argument('--latents', type=Path, default=None, help='Course BC latents (derived/latents-smwm-c3)')
    p.add_argument('--max-sigma', type=float, default=.04, help='BC episodes with action noise <= this (original: 0.04)')
    p.add_argument('--bc-weight', type=float, default=1., help='Share of each batch from the BC source')
    p.add_argument('--kf-data', type=Path, nargs='*', default=[], help='render_encode datasets with policy_targets')
    p.add_argument('--kf-weights', type=float, nargs='*', default=None, help='Batch share per --kf-data dataset')
    p.add_argument('--kf-exclude', nargs='*', default=[],
                   help='Skip --kf-data episodes whose condition contains any of these strings '
                        '(e.g. "early_release+" drops scripted-train\'s placement-2 condition, not fail-allpos\' ":any")')
    p.add_argument('--stats-from', type=Path, default=Path('checkpoints/stack-baseline/df-smwm-c1-sigma04.pt'),
                   help='Policy checkpoint whose latent/action mean/std every run reuses')
    p.add_argument('--world-model', default='checkpoints/stack-baseline/smwm-c3.pt',
                   help='World model the latents came from (recorded as the agent encoder)')
    p.add_argument('--goal-dim', type=int, default=192, help='0: unconditioned (original model)')
    p.add_argument('--goal-offset', type=int, nargs=2, default=[1, 24], metavar=('MIN', 'MAX'),
                   help='Hindsight goal: Delta blocks ahead, uniform in [MIN, MAX]')
    p.add_argument('--goal-drop', type=float, default=.3, help='Goal dropout probability')
    p.add_argument('--context', type=int, default=1)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=200000)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--log-every', type=int, default=500)
    p.add_argument('--eval-every', type=int, default=5000)
    p.add_argument('--save-every', type=int, default=20000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-compile', action='store_true', help='Train the network eagerly (no torch.compile)')
    args = p.parse_args()
    if (args.cache is None) != (args.latents is None):
        raise SystemExit('--cache and --latents go together')
    if args.cache is None and not args.kf_data:
        raise SystemExit('no data: give --cache/--latents and/or --kf-data')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    log = TrainLogger(args.out, args.steps)

    ref = torch.load(args.stats_from, map_location='cpu', weights_only=False)['info']
    a_mean, a_std = np.asarray(ref['action_mean'], np.float32), np.asarray(ref['action_std'], np.float32)
    z_mean = torch.tensor(ref['z_mean'], dtype=torch.float32, device=device)
    z_std = torch.tensor(ref['z_std'], dtype=torch.float32, device=device)
    sources, weights, meta = [], [], {}
    if args.cache is not None:
        src, m = bc_source(args.cache, args.latents, args.max_sigma, a_mean, a_std, device)
        sources.append(src), weights.append(args.bc_weight)
        meta['bc'] = dict(cache=str(args.cache), latents=str(args.latents), max_sigma=args.max_sigma,
                          episodes=m['episodes'], frames=m['frames'])
        mismatch = float(np.abs(np.asarray(m['latents_stats']['mean'])-ref['z_mean']).max())
        log.info(f'BC latents: {m["episodes"]:,} episodes, {m["frames"]:,} frames '
                 f'(latent mean differs from --stats-from by at most {mismatch:.2e})')
    kw = args.kf_weights or [1.]*len(args.kf_data)
    if len(kw) != len(args.kf_data):
        raise SystemExit('--kf-weights needs one value per --kf-data dataset')
    for i, (path, w) in enumerate(zip(args.kf_data, kw)):
        src, m = kf_source(f'kf{i}', path, a_mean, a_std, device, args.kf_exclude)
        sources.append(src), weights.append(w)
        meta[src.name] = dict(path=str(path), episodes=m['episodes'], excluded=m['excluded'], frames=m['frames'])
        if args.kf_exclude:
            log.info(f'{path}: kept {m["episodes"]:,} episodes, excluded {m["excluded"]:,} '
                     f'(condition contains any of {args.kf_exclude})')
    shares = np.asarray(weights)/sum(weights)
    counts = np.floor(shares*args.batch).astype(int)
    counts[0] += args.batch-counts.sum()
    for src, share, c in zip(sources, shares, counts):
        log.info(f'source {src.name}: {len(src.train):,} train anchors, {len(src.val):,} val anchors, '
                 f'{share:.0%} of each batch ({c})  {meta[src.name].get("path", meta[src.name].get("cache"))}')

    cfg = PolicyConfig(latent_dim=len(ref['z_mean']), context=args.context, horizon=args.horizon, dim=args.dim,
                       depth=args.depth, heads=args.heads, mlp=4*args.dim, goal_dim=args.goal_dim)
    model = DFPolicy(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if not args.no_compile:
        model.forward = torch.compile(model.forward)   # ~1.25x faster training (the EMA copy stays eager)
    decay, other = [], []
    for name, prm in model.named_parameters():
        (decay if prm.ndim >= 2 and name not in ('pos', 'goal_pos', 'goal_null') else other).append(prm)
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=args.weight_decay), dict(params=other, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    info = dict(args={k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items()},
                encoder=args.world_model, z_mean=ref['z_mean'], z_std=ref['z_std'],
                action_mean=a_mean.tolist(), action_std=a_std.tolist(), sources=meta,
                goal=dict(dim=args.goal_dim, kind='hindsight', offset=args.goal_offset, drop=args.goal_drop,
                          normalization='z_mean/z_std') if args.goal_dim else None,
                parameters=sum(prm.numel() for prm in model.parameters()))
    (args.out/'run.json').write_text(json.dumps(dict(config=asdict(cfg), **info), indent=1))
    log.info(f'model: {info["parameters"]/1e6:.1f}M parameters, goal_dim {args.goal_dim}, '
             f'goal offset {args.goal_offset[0]}-{args.goal_offset[1]} blocks, goal dropout {args.goal_drop}')

    gen = torch.Generator(device).manual_seed(args.seed)
    running = []
    for step in range(1, args.steps+1):
        parts = []
        for src, c in zip(sources, counts):
            if c:
                anchors = src.train[torch.randint(len(src.train), (int(c),), device=device, generator=gen)]
                parts.append(src.batch(anchors, args.context, args.horizon, args.goal_offset, z_mean, z_std, gen))
        ctx, actions, mask, goal = (torch.cat(x) for x in zip(*parts))
        with autocast(dtype):
            if args.goal_dim:
                keep = torch.rand(len(ctx), device=device, generator=gen) >= args.goal_drop
                loss = model.loss(ctx, actions, mask, gen, goal, keep)
            else:
                loss = model.loss(ctx, actions, mask, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step()
        sched.step()
        with torch.no_grad():
            decay_ema = min(args.ema, (1+step)/(10+step))
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1-decay_ema)
        running.append((loss.item(), grad))
        if step % args.log_every == 0 or step == args.steps:
            l, g = np.mean(running, 0)
            running = []
            log.train(step, loss=float(l), lr=sched.get_last_lr()[0], grad=float(g))
        if step % args.eval_every == 0 or step == args.steps:
            vloss, metrics = evaluate(ema, sources, args, z_mean, z_std)
            log.val(step, loss=vloss, **metrics)
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
    save_policy(args.out/'policy.pt', ema, dict(info, step=args.steps))
    model_check, _ = load_policy(args.out/'policy.pt', device)
    log.info(f'saved {args.out/"policy.pt"} (goal_dim {model_check.cfg.goal_dim})')
    log.close()


if __name__ == '__main__':
    main()
