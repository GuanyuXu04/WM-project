"""Add hand-box contact labels to an existing render_encode dataset (frame_touch.npy, kf_touch.npy).

touch = at least two hand parts press some box (signals.row_hand_parts >= 2, the same rule as the
evaluator's grasp statistic). Read from the recorded privileged arrays; no re-rendering needed.

  python -m assignment.training.subgoal.add_touch --data dataset/keyframes/scripted-train-latents
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

STRIDE = 5


def touch_steps(force):
    """(T+1,) bool from object_hand_normal_force (T+1, N, 6)."""
    from assignment.training.data.signals import CONTACT_FORCE_N
    return ((force > CONTACT_FORCE_N).sum(-1) >= 2).any(-1)


def episode(job):
    root, episode_id, length, kf_steps = job
    with np.load(Path(root)/'episodes'/episode_id/'privileged.npz') as f:
        touch = touch_steps(f['object_hand_normal_force'])
    return touch[np.arange(length)*STRIDE], touch[kf_steps]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    index = json.loads((args.data/'index.json').read_text())
    kf_step = np.load(args.data/'kf_step.npy')
    jobs = [(e['root'], e['episode_id'], e['length'], kf_step[e['kf_start']:e['kf_start']+e['kf_count']])
            for e in index['episodes']]
    with ProcessPoolExecutor(args.workers) as pool:
        out = list(pool.map(episode, jobs, chunksize=8))
    frame = np.concatenate([o[0] for o in out])
    kf = np.concatenate([o[1] for o in out])
    assert len(frame) == index['frames'] and len(kf) == index['keyframes']
    np.save(args.data/'frame_touch.npy', frame)
    np.save(args.data/'kf_touch.npy', kf)
    print(json.dumps(dict(frames=len(frame), touch_rate=float(frame.mean()), keyframes=len(kf),
                          kf_touch_rate=float(kf.mean()))))


if __name__ == '__main__':
    main()
