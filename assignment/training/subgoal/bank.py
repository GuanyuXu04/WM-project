"""Reference bank for the keyframe planner: nearest-neighbour sets and warning thresholds.

The planner cannot know the true next keyframe on the policy's own states, so it raises warnings
when the generator behaves unlike it does on held-out scripted scenes:

  unfamiliar_input   current latent is far from every training frame
  implausible_goal   generated subgoal is far from every real training keyframe
  far_jump           generated subgoal is much farther from the current latent than usual
  unsure_phase       type-head confidence is low

Each threshold is the 99th percentile (1st for confidence) of that quantity on held-out
scripted frames (labels.gen_split == 'val'), so on in-distribution states each warning fires on
about 1% of blocks. Distances are squared L2 divided by gap2 (median squared latent distance
between consecutive keyframes), so 1.0 means "one typical keyframe step".

  python -m assignment.training.subgoal.bank --data dataset/keyframes/scripted-train-latents \
      --generator checkpoints/keyframe/generator-v1/generator.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.subgoal.generator import load_generator

WARNINGS = ('unfamiliar_input', 'implausible_goal', 'far_jump', 'unsure_phase')


def nearest(x, bank, chunk=4096):
    """Squared distance from each row of x to its nearest row of bank (both on the same device)."""
    out = []
    for i in range(0, len(x), chunk):
        out.append(torch.cdist(x[i:i+chunk].float(), bank.float()).min(-1).values.square())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='render_encode output folder')
    p.add_argument('--generator', type=Path, required=True)
    p.add_argument('--out', type=Path, default=None, help='Default: bank.npz next to the generator')
    p.add_argument('--bank-frames', type=int, default=50000)
    p.add_argument('--bank-keyframes', type=int, default=50000)
    p.add_argument('--reference', type=int, default=20000, help='Held-out frames used for the thresholds')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    device = 'cuda'
    rng = np.random.default_rng(args.seed)
    index = json.loads((args.data/'index.json').read_text())
    z = np.load(args.data/'z.npy', mmap_mode='r')
    kf_z = np.load(args.data/'kf_z.npy')
    next_kf = np.load(args.data/'next_kf.npy')
    generator, info = load_generator(args.generator, device)
    gap2 = float(info['gap2'])
    exclude = info['args'].get('exclude') or []
    frame_split = np.zeros(len(z), bool)   # True = held out
    first = np.zeros(len(z), np.int64)
    kf_split = np.zeros(len(kf_z), bool)
    keep = np.zeros(len(z), bool)
    for e in index['episodes']:
        s, n, ks, kn = e['start'], e['length'], e['kf_start'], e['kf_count']
        val = e['gen_split'] == 'val'
        frame_split[s:s+n], first[s:s+n], kf_split[ks:ks+kn] = val, s, val
        keep[s:s+n] = not any(x in e['condition'] for x in exclude)
    pick = lambda ids, n: np.sort(rng.choice(ids, min(n, len(ids)), replace=False))
    frames = pick(np.flatnonzero(~frame_split & keep), args.bank_frames)
    keyframes = pick(np.flatnonzero(~kf_split), args.bank_keyframes)
    reference = pick(np.flatnonzero(frame_split & keep & (next_kf >= 0)), args.reference)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
    bank_frames, bank_kf = t(z[frames]), t(kf_z[keyframes])
    # Generator behaviour on held-out scripted frames (same context rule as training: last C, clamped).
    C = generator.cfg.context
    ctx_idx = np.maximum(reference[:, None]-np.arange(C-1, -1, -1), first[reference][:, None])
    ctx = t(z[ctx_idx.ravel()].astype(np.float32)).view(len(reference), C, -1)
    goals, confs = [], []
    with torch.no_grad():
        for i in range(0, len(ctx), 4096):
            g, _, probs, _ = generator.predict(ctx[i:i+4096])
            goals.append(g)
            confs.append(probs.max(-1).values)
    goals, confs = torch.cat(goals), torch.cat(confs)
    stats = dict(
        unfamiliar_input=(nearest(ctx[:, -1], bank_frames)/gap2).cpu().numpy(),
        implausible_goal=(nearest(goals, bank_kf)/gap2).cpu().numpy(),
        far_jump=((goals-ctx[:, -1]).square().sum(-1)/gap2).cpu().numpy(),
        unsure_phase=confs.cpu().numpy())
    thresholds = {k: float(np.percentile(v, 1 if k == 'unsure_phase' else 99)) for k, v in stats.items()}
    summary = {k: dict(p50=float(np.median(v)), p95=float(np.percentile(v, 5 if k == 'unsure_phase' else 95)),
                       threshold=thresholds[k]) for k, v in stats.items()}
    out = args.out or args.generator.parent/'bank.npz'
    np.savez(out, frames=z[frames].astype(np.float16), keyframes=kf_z[keyframes].astype(np.float16),
             info=np.array(json.dumps(dict(data=str(args.data), generator=str(args.generator), gap2=gap2,
                                           thresholds=thresholds, summary=summary, warnings=list(WARNINGS)))))
    print(json.dumps(dict(out=str(out), frames=len(frames), keyframes=len(keyframes),
                          reference=len(reference), summary=summary), indent=1))


def load_bank(path, device='cuda'):
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    info = json.loads(str(d.pop('info')))
    t = lambda x: torch.from_numpy(x).to(device)
    return dict(info=info, frames=t(d['frames']), keyframes=t(d['keyframes']))


if __name__ == '__main__':
    main()
