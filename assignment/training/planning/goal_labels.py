"""Ground-truth hand state at every subgoal, by replaying the scripted reference runs.

The subgoal frames in goals.npz come from a deterministic scripted run of each scene (goals.py). This
replays that run and reads the privileged simulator state at every subgoal step:
  hold[j]    some non-structure box is lifted and held (signals.row_lifted)
  contact[j] >= 2 hand parts press a non-structure box
  placed[j]  boxes in the goal-zone structure
Used to (1) check the probe's subgoal predictions and (2) run the -recover planners with perfect
subgoal labels (evaluate.py --recover-labels oracle).

Usage:
    python -m assignment.training.planning.goal_labels --goals checkpoints/stack-baseline/goals-every80.npz \\
        --out checkpoints/stack-baseline/goal-labels-every80.npz
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _init():
    os.environ.setdefault('MUJOCO_GL', 'egl')


def scene_labels(job):
    seed, sub_steps, horizon = job
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.signals import row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), seed)
    env.reset(('init', seed))
    policy = ScriptedStackPolicy(env.env, 'nominal', seed, recovery=True)
    want = {int(s): j for j, s in enumerate(sub_steps)}
    n = len(sub_steps)
    hold, contact, placed = np.full(n, -1, np.int8), np.full(n, -1, np.int8), np.full(n, -1, np.int8)
    for step in range(horizon):
        action, _ = policy.action(env.env, env.env.elapsed_steps)
        if action is None:
            break
        _, _, terminated, truncated, info = env.step(action)
        j = want.get(step + 1)
        if j is not None:
            row = env.env.history[-1]
            hold[j] = (row_lifted(row) & ~env.members).any()
            contact[j] = ((row_hand_parts(row)[0] >= 2) & ~env.members).any()
            placed[j] = info['placed']
        if terminated or truncated or (hold >= 0).all():
            break
    env.close()
    # goals.py ends the dense sequence with the final-stage frame, whose step can repeat the last one
    for j in range(n):
        if hold[j] < 0 and j:
            hold[j], contact[j], placed[j] = hold[j - 1], contact[j - 1], placed[j - 1]
    return seed, hold, contact, placed


def load_goal_labels(path):
    """{scene_seed: (hold (M,), contact (M,))} int8 arrays from a goal-labels .npz."""
    with np.load(path) as f:
        return {int(s): (f['hold'][i, :f['count'][i]], f['contact'][i, :f['count'][i]])
                for i, s in enumerate(f['seeds'])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--goals', type=Path, default=PROJECT_ROOT / 'checkpoints/stack-baseline/goals-every80.npz')
    ap.add_argument('--out', type=Path, default=PROJECT_ROOT / 'checkpoints/stack-baseline/goal-labels-every80.npz')
    ap.add_argument('--horizon', type=int, default=1795)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    with np.load(args.goals) as g:
        seeds, steps, count = g['seeds'], g['sub_steps'], g['sub_count']
    jobs = [(int(s), steps[i, :count[i]].tolist(), args.horizon) for i, s in enumerate(seeds)]
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        res = {r[0]: r[1:] for r in pool.map(scene_labels, jobs)}
    M = steps.shape[1]
    arr = {k: np.full((len(seeds), M), -1, np.int8) for k in ('hold', 'contact', 'placed')}
    for i, s in enumerate(seeds):
        for k, v in zip(('hold', 'contact', 'placed'), res[int(s)]):
            arr[k][i, :len(v)] = v
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, seeds=seeds, count=count, sub_steps=steps, **arr)
    missing = int(sum((arr['hold'][i, :count[i]] < 0).sum() for i in range(len(seeds))))
    print(f'{len(seeds)} scenes -> {args.out}  (unlabelled subgoals: {missing})')
    for i in range(min(5, len(seeds))):
        h, c = arr['hold'][i, :count[i]], arr['contact'][i, :count[i]]
        print(f'  {int(seeds[i])}  hold    {"".join("H" if x == 1 else "." for x in h)}\n'
              f'  {" " * len(str(int(seeds[i])))}  contact {"".join("C" if x == 1 else "." for x in c)}')


if __name__ == '__main__':
    main()
