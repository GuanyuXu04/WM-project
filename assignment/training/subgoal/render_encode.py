"""Build the keyframe dataset from physics-only scripted recordings (collect.py --no-render).

One process, one GPU: for every episode, re-render the 128 px tiled front|side frame at every
block boundary (observation 5k) and at every keyframe from the saved integration states, encode
them with the frozen world-model encoder, and store latents only (no frames). Episodes of the
same scene share one environment, so only one renderer per scene is created.

Per episode a part file parts/<episode_id>.npz is written (resumable); --merge (default on)
concatenates parts into:

  z.npy (F, 192) f16          raw encoder latents of block frames
  actions.npy (F, 125) f32    executed raw actions following each block frame (zeros past STOP)
  next_kf.npy (F,) i32        global index into kf_* of the next keyframe (-1: none)
  tau.npy (F,) f32            blocks until that keyframe
  frame_*.npy                 readout targets per block frame (hand point, joints, held box, box poses)
  kf_z.npy (K, 192) f16, kf_type/kf_object/kf_flags/kf_step/kf_episode.npy, kf_* readout targets
  index.json                  episodes (start, length, kf_start, kf_count, scene, condition, gen_split, ...)

For gen_split=val episodes, keyframes are also rendered at --bank-size px per view as JPEGs in
bank/<episode_id>/kf_<j>.jpg (diagnostic nearest-neighbour panel). --preview N writes keyframe
galleries (one row per pick-and-place attempt) for the first N episodes to preview/.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

STRIDE = 5


def tile(frames):
    """(N, V, H, W, 3) -> (N, H, V*W, 3), the agent's front|side layout."""
    return np.concatenate(list(frames.transpose(1, 0, 2, 3, 4)), axis=2)


class Encoder:
    def __init__(self, path, device='cuda', batch=256):
        import torch
        from assignment.training.training.jepa import amp_dtype, load_model
        self.torch, self.device, self.batch = torch, device, batch
        self.model, _ = load_model(path, device)
        self.dtype = amp_dtype()

    def __call__(self, frames):
        torch = self.torch
        out = []
        with torch.no_grad(), torch.autocast('cuda', self.dtype):
            for i in range(0, len(frames), self.batch):
                x = torch.from_numpy(np.ascontiguousarray(frames[i:i+self.batch])).to(self.device)[:, None]
                out.append(self.model.encode(x)[:, 0].float().cpu().numpy())
        return np.concatenate(out).astype(np.float16)


def readout_targets(truth, proprio, steps):
    """Physical quantities at observation `steps`, for the latent->state readout (diagnostics)."""
    from assignment.training.subgoal.labels import held_objects
    held = held_objects(truth)[steps]
    pose = truth['object_pose'][steps]
    held_xyz = np.where(held[:, None] >= 0, pose[np.arange(len(steps)), np.maximum(held, 0), :3], np.nan)
    return dict(hand=truth['hand_point'][steps].astype(np.float32), joints=proprio[steps, :25].astype(np.float32),
                held=held.astype(np.int8), held_xyz=held_xyz.astype(np.float32), pose=pose.astype(np.float32))


def gallery(images, keys, names, columns=10):
    """Grid: one row per attempt (a new row starts at each attempt's first keyframe), one column per type."""
    from assignment.training.planning.diag import hud
    h, w = images.shape[1:3]
    rows, row, last = [], {}, -1
    for img, k in zip(images, keys):
        if k.type <= last or k.type in row:
            rows.append(row)
            row = {}
        row[k.type] = hud(img, [f'{names[k.type]} s{k.step} o{k.object} f{k.flags}'], size=max(10, h//14))
        last = k.type
    rows.append(row)
    blank = np.zeros((h, w, 3), np.uint8)
    return np.concatenate([np.concatenate([r.get(t, blank) for t in range(columns)], axis=1) for r in rows], axis=0)


def process_scene(episodes, out, encoder, args, preview_ids):
    import mujoco
    from PIL import Image
    from cube_pick.recording import scene_config
    from cube_pick.varied_boxes import VariedBoxEnv
    from assignment.training.data.recording import STATE_SPEC, render_states
    from assignment.training.planning.diag import DiagRenderer
    from assignment.training.subgoal.labels import TYPES, episode_keyframes, frame_targets, gen_split
    env = diag = None
    try:
        for root, record in episodes:
            part = out/'parts'/f"{record['episode_id']}.npz"
            if part.exists():
                continue
            meta = json.loads((root/record['metadata']).read_text())
            if env is None:
                env = VariedBoxEnv(config=scene_config(meta), resolution=args.resolution)
            with np.load(root/record['privileged']) as f:
                truth = {k: f[k] for k in ('integration_state', 'phases', 'hand_point', 'object_pose',
                                           'object_table_contacts', 'object_contacts', 'object_hand_contacts',
                                           'object_bounds')}
            with np.load(root/record['observations']) as f:
                proprio, actions = f['proprio'], f['actions']
            control = int(meta['control_steps'])
            keys = episode_keyframes(truth['phases'], truth['hand_point'], truth['object_pose'], control,
                                     meta.get('controller_events'))
            n_frames = control//STRIDE+1
            frame_steps = np.arange(n_frames)*STRIDE
            kf_steps = np.array([k.step for k in keys], np.int64)
            steps = np.r_[frame_steps, kf_steps]
            frames = tile(render_states(env, [truth['integration_state'][t] for t in steps]))
            z = encoder(frames)
            next_kf, tau = frame_targets(keys, n_frames, STRIDE)
            blocks = np.zeros((n_frames, STRIDE*25), np.float32)
            m = control//STRIDE
            blocks[:m] = actions[:m*STRIDE].reshape(m, -1)
            fr, kr = readout_targets(truth, proprio, frame_steps), readout_targets(truth, proprio, kf_steps)
            split = gen_split(record['scene_seed'])
            hires = None
            if keys and (split == 'val' or record['episode_id'] in preview_ids):
                if diag is None:
                    diag = DiagRenderer(env, args.bank_size)
                data = mujoco.MjData(env.model)
                hires = []
                for t in kf_steps:
                    mujoco.mj_setState(env.model, data, truth['integration_state'][t], STATE_SPEC)
                    mujoco.mj_forward(env.model, data)
                    hires.append(diag.render(data))
                hires = np.stack(hires)
            if hires is not None and split == 'val':
                folder = out/'bank'/record['episode_id']
                folder.mkdir(parents=True, exist_ok=True)
                for j, img in enumerate(hires):
                    Image.fromarray(img).save(folder/f'kf_{j:03d}.jpg', quality=90)
            if hires is not None and record['episode_id'] in preview_ids:
                small = np.stack([np.asarray(Image.fromarray(img).resize((img.shape[1]//2, img.shape[0]//2)))
                                  for img in hires])
                (out/'preview').mkdir(exist_ok=True)
                Image.fromarray(gallery(small, keys, TYPES)).save(out/'preview'/f"{record['episode_id']}.jpg",
                                                                 quality=88)
            np.savez(part, z=z[:n_frames], kf_z=z[n_frames:], actions=blocks, next_kf=next_kf, tau=tau,
                     kf_step=kf_steps.astype(np.int32), kf_type=np.array([k.type for k in keys], np.int8),
                     kf_object=np.array([k.object for k in keys], np.int8),
                     kf_flags=np.array([k.flags for k in keys], np.int8),
                     **{f'frame_{k}': v for k, v in fr.items()}, **{f'kf_{k}': v for k, v in kr.items()},
                     info=np.array(json.dumps(dict(
                         episode_id=record['episode_id'], root=str(root), scene_seed=int(record['scene_seed']),
                         condition=record['condition'], control_steps=control, gen_split=split,
                         outcome_class=record['outcome_class'],
                         final_count=int(record['outcome']['scored_object_count']) if record['outcome'] else None))))
    finally:
        if diag is not None:
            diag.close()
        if env is not None:
            env.close()


def merge(out):
    parts = sorted((out/'parts').glob('*.npz'))
    episodes, arrays, start, kf_start = [], {}, 0, 0
    for p in parts:
        with np.load(p) as f:
            d = {k: f[k] for k in f.files}
        info = json.loads(str(d.pop('info')))
        n, k = len(d['z']), len(d['kf_z'])
        d['next_kf'] = np.where(d['next_kf'] >= 0, d['next_kf']+kf_start, -1).astype(np.int32)
        d['kf_episode'] = np.full(k, len(episodes), np.int32)
        for key, value in d.items():
            arrays.setdefault(key, []).append(value)
        episodes.append(dict(info, start=start, length=n, kf_start=kf_start, kf_count=k))
        start, kf_start = start+n, kf_start+k
    for key, values in arrays.items():
        np.save(out/f'{key}.npy', np.concatenate(values))
    from assignment.training.subgoal.labels import TYPES
    index = dict(schema='keyframe-latents-v1', stride=STRIDE, frames=start, keyframes=kf_start, types=list(TYPES),
                 episodes=episodes)
    (out/'index.json').write_text(json.dumps(index))
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True, help='collect.py output folders (manifest.json)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path('checkpoints/stack-baseline/smwm-c3.pt'))
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--bank-size', type=int, default=384)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--preview', type=int, default=8, help='Keyframe galleries for the first N episodes')
    p.add_argument('--limit', type=int, default=None, help='Process at most N episodes (smoke test)')
    p.add_argument('--no-merge', action='store_true')
    args = p.parse_args()
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    (args.out/'parts').mkdir(parents=True, exist_ok=True)
    jobs = []
    for root in args.data:
        manifest = json.loads((root/'manifest.json').read_text())
        jobs += [(root, r) for r in manifest['episodes'] if r['execution_status'] == 'ok']
    jobs.sort(key=lambda j: (j[1]['scene_seed'], j[1]['episode_id']))
    if args.limit:
        jobs = jobs[:args.limit]
    # Preview the first episode of each condition, then the earliest remaining ones.
    seen, preview = set(), []
    for _, r in jobs:
        if r['condition'] not in seen:
            seen.add(r['condition'])
            preview.append(r['episode_id'])
    preview = set(preview[:args.preview])
    encoder = Encoder(args.model, batch=args.batch)
    scenes = {}
    for root, r in jobs:
        scenes.setdefault(r['scene_seed'], []).append((root, r))
    t0 = time.time()
    for i, (seed, episodes) in enumerate(scenes.items()):
        process_scene(episodes, args.out, encoder, args, preview)
        if i % 10 == 0 or i == len(scenes)-1:
            print(json.dumps(dict(stage='render_encode', scenes=i+1, of=len(scenes), seconds=round(time.time()-t0))),
                  flush=True)
    if not args.no_merge:
        index = merge(args.out)
        print(json.dumps(dict(stage='merged', frames=index['frames'], keyframes=index['keyframes'],
                              episodes=len(index['episodes']))), flush=True)
        from assignment.training.subgoal.policy_targets import build
        build(args.out)   # clean_actions / action_mask / post_failure for policy training
        print(json.dumps(dict(stage='policy_targets', out=str(args.out))), flush=True)


if __name__ == '__main__':
    main()
