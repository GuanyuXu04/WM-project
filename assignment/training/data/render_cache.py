"""Render + encode physics-only recordings (collect.py --no-render) into the course BC data format.

Writes the two folders that train_policy.py / train_policy_gc.py (--cache, --latents) read, in the same
format as the course's dataset/derived/jepa-cache-4cube-20k + latents-smwm-c3, without storing any image
(the course's frames.u8 takes ~100 KB per frame):

  CACHE/index.json      schema stack-jepa-cache-v0.1: frames, stride 5, action_dim 125, action_mean / std
                        (train split), episodes [{episode_id, root, split, scene_seed, start, length,
                        control_steps, sigma, outcome, placed}]
  CACHE/actions.f32     (frames, 125) executed raw actions of the 5 control steps after each frame
                        (zeros for the episode's last frame), as data/cache.py
  LATENTS/latents.f16   (frames, 192) frozen-encoder latents of the 128 px front|side frame
  LATENTS/latents.json  encoder, model config, dim, train-split latent mean / std, as data/encode.py

Frame k of an episode is the state at control step 5k, k = 0 .. transitions // 5, exactly the frames
data/cache.py keeps from the recorded RGB. It is re-rendered from the saved integration state with the
recorder's own render path (recording.render_states), so the pixels are those the recorder would have saved.
One process, one GPU, one environment per scene. Resumable: finished episodes are listed in
LATENTS/progress.txt, and rerunning the same command continues where it stopped.

  python -m assignment.training.data.render_cache --data dataset/bc-fast/rollouts \\
      --cache dataset/bc-fast/cache --latents dataset/bc-fast/latents-smwm-c3
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np

STRIDE = 5
ACTION_DIM = 25*STRIDE


def plan(roots):
    """Episode list with frame offsets (manifest order of each folder, folders in the given order)."""
    episodes, offset = [], 0
    for root in roots:
        manifest = json.loads((root/'manifest.json').read_text())
        for r in manifest['episodes']:
            meta = json.loads((root/r['metadata']).read_text())
            count = int(r['transitions'])//STRIDE+1
            episodes.append(dict(episode_id=r['episode_id'], root=str(root), split=r['split'],
                                 scene_seed=int(r['scene_seed']), start=offset, length=count,
                                 control_steps=int(r['control_steps']), sigma=meta['noise'].get('sampled_sigma'),
                                 outcome=r['outcome_class'], placed=int(meta['outcome']['scored_object_count']),
                                 files=dict(metadata=r['metadata'], observations=r['observations'],
                                            privileged=r['privileged'])))
            offset += count
    return episodes, offset


def stats(array, episodes, rows_per_episode=None, sample=None, seed=0):
    """Mean / std over train-split rows (all episodes if none is train); rows_per_episode(e) -> row range."""
    train = [e for e in episodes if e['split'] == 'train'] or episodes
    rows = np.concatenate([rows_per_episode(e) for e in train])
    if sample and len(rows) > sample:
        rows = np.sort(np.random.default_rng(seed).choice(rows, sample, replace=False))
    s, s2 = np.zeros(array.shape[1]), np.zeros(array.shape[1])
    for i in range(0, len(rows), 1 << 18):
        x = np.asarray(array[rows[i:i+(1 << 18)]], np.float64)
        if not np.isfinite(x).all():
            raise SystemExit('non-finite values in the written arrays')
        s, s2 = s+x.sum(0), s2+np.square(x).sum(0)
    mean = s/len(rows)
    return mean, np.sqrt(np.maximum(s2/len(rows)-mean**2, 1e-12))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True, help='collect.py --no-render output folders')
    p.add_argument('--cache', type=Path, required=True, help='Output: index.json + actions.f32')
    p.add_argument('--latents', type=Path, required=True, help='Output: latents.f16 + latents.json')
    p.add_argument('--model', type=Path, default=Path('checkpoints/stack-baseline/smwm-c3.pt'),
                   help='Frozen world model whose encoder makes the latents')
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--batch', type=int, default=256)
    args = p.parse_args()
    os.environ.setdefault('MUJOCO_GL', 'egl')
    from cube_pick.recording import scene_config
    from cube_pick.varied_boxes import VariedBoxEnv
    from assignment.training.data.cache import CACHE_SCHEMA
    from assignment.training.data.recording import render_states
    from assignment.training.subgoal.render_encode import Encoder, tile

    episodes, total = plan(args.data)
    encoder = Encoder(args.model, batch=args.batch)
    dim = encoder.model.cfg.dim
    args.cache.mkdir(parents=True, exist_ok=True)
    args.latents.mkdir(parents=True, exist_ok=True)
    plan_file = args.latents/'plan.json'
    key = [(e['episode_id'], e['start'], e['length']) for e in episodes]
    if plan_file.exists() and json.loads(plan_file.read_text()) != [list(k) for k in key]:
        raise SystemExit(f'{args.latents} was started with a different episode list; use a new folder')
    plan_file.write_text(json.dumps(key))
    mode = 'r+' if (args.latents/'latents.f16').exists() and (args.cache/'actions.f32').exists() else 'w+'
    latents = np.memmap(args.latents/'latents.f16', np.float16, mode, shape=(total, dim))
    actions = np.memmap(args.cache/'actions.f32', np.float32, mode, shape=(total, ACTION_DIM))
    progress = args.latents/'progress.txt'
    done = set(progress.read_text().split()) if progress.exists() and mode == 'r+' else set()
    if mode == 'w+' and progress.exists():
        progress.unlink()
    todo = [e for e in episodes if e['episode_id'] not in done]
    scenes = {}
    for e in todo:
        scenes.setdefault((e['root'], e['scene_seed']), []).append(e)
    print(f'{len(episodes)} episodes, {total:,} frames; {len(done)} done, {len(todo)} to render in {len(scenes)} scenes '
          f'-> {args.cache} + {args.latents}', flush=True)
    t0, frames_done, last = time.time(), 0, 0.
    with open(progress, 'a') as log:
        for i, ((root, _), group) in enumerate(scenes.items()):
            root = Path(root)
            env = None
            try:
                for e in group:
                    if env is None:
                        meta = json.loads((root/e['files']['metadata']).read_text())
                        env = VariedBoxEnv(config=scene_config(meta), resolution=args.resolution)
                    with np.load(root/e['files']['privileged']) as f:
                        states = f['integration_state']
                    with np.load(root/e['files']['observations']) as f:
                        raw = f['actions']
                    n = e['length']
                    steps = np.arange(n)*STRIDE
                    if len(states) <= steps[-1] or len(raw) < (n-1)*STRIDE:
                        raise SystemExit(f"{e['episode_id']}: {len(states)} states / {len(raw)} actions for {n} frames")
                    s = e['start']
                    latents[s:s+n] = encoder(tile(render_states(env, [states[t] for t in steps])))
                    block = np.zeros((n, ACTION_DIM), np.float32)
                    block[:n-1] = raw[:(n-1)*STRIDE].reshape(n-1, ACTION_DIM)
                    actions[s:s+n] = block
                    latents.flush()
                    actions.flush()
                    log.write(e['episode_id']+'\n')
                    log.flush()
                    frames_done += n
            finally:
                if env is not None:
                    env.close()
            now = time.time()-t0
            if now-last >= 60 or i == len(scenes)-1:
                last = now
                rate = frames_done/max(now, 1e-9)
                left = sum(e['length'] for g in list(scenes.values())[i+1:] for e in g)
                print(f'[{i+1}/{len(scenes)} scenes] {frames_done:,} frames in {now/60:.1f} min ({rate:.0f}/s) | '
                      f'ETA {left/max(rate, 1e-9)/60:.1f} min', flush=True)
    a_mean, a_std = stats(actions, episodes, lambda e: np.arange(e['start'], e['start']+e['length']-1))
    raw_mean = a_mean.reshape(STRIDE, 25).mean(0)
    raw_std = np.sqrt((a_std.reshape(STRIDE, 25)**2+a_mean.reshape(STRIDE, 25)**2).mean(0)-raw_mean**2)
    index = dict(schema=CACHE_SCHEMA, roots=[str(r) for r in args.data], stride=STRIDE, frames=total,
                 frame_shape=[args.resolution, 2*args.resolution, 3], views='front|side tiled along width (not stored)',
                 action_dim=ACTION_DIM, action_mean=raw_mean.tolist(), action_std=raw_std.tolist(),
                 episodes=[{k: v for k, v in e.items() if k != 'files'} for e in episodes])
    (args.cache/'index.json').write_text(json.dumps(index))
    z_mean, z_std = stats(latents, episodes, lambda e: np.arange(e['start'], e['start']+e['length']), sample=200000)
    (args.latents/'latents.json').write_text(json.dumps(dict(
        model=str(args.model), model_config=asdict(encoder.model.cfg), cache=str(args.cache), frames=total, dim=dim,
        mean=z_mean.tolist(), std=z_std.tolist()), indent=1))
    splits = {s: sum(e['split'] == s for e in episodes) for s in ('train', 'val', 'test')}
    print(json.dumps(dict(stage='done', episodes=len(episodes), frames=total, splits=splits,
                          minutes=round((time.time()-t0)/60, 1))), flush=True)


if __name__ == '__main__':
    main()
