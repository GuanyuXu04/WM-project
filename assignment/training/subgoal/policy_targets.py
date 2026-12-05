"""Policy-training labels for a render_encode latent dataset (no re-rendering).

Writes, next to z.npy (one row per block frame):
  clean_actions.npy (F, 125) f32  the scripted controller's *clean* commands (`policy_actions`) for the 5
                                  control steps after each block frame: DART-style labels on the executed,
                                  possibly noise-perturbed trajectory (zeros past the agent's stop)
  action_mask.npy   (F,) bool     the block's label is usable: inside the agent's steps and not part of an
                                  intervened attempt
  post_failure.npy  (F,) bool     the frame is at or after the episode's first failure event
  policy_targets.json             mask statistics per condition

Intervened attempt: the injected failures (weak_grip, early_release, offset, miss_grasp, sweep) are
produced *by* the controller's own commands, so those labels must not be imitated. The whole attempt
that contains the intervention, from its `clear` phase to the next `clear` (or the end), is masked;
the states that follow it (the recovery) keep their clean labels. Plan variation (+vary), shuffled box
order and action noise are legitimate behaviour and are not masked.

  python -m assignment.training.subgoal.policy_targets --data dataset/keyframes/scripted-train-latents
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

STRIDE = 5
FAIL = ('grasp_failure', 'drop', 'collapse', 'ground_fall', 'regrasp')
MASKED_MODES = ('weak_grip', 'early_release', 'offset', 'miss_grasp')


def intervened_window(meta, phases, control):
    """[start, end) control steps of the intervened attempt, or None."""
    step = meta.get('intervention_step')
    params = meta.get('policy_parameters') or {}
    if step is None and params.get('sweep') and params['sweep'].get('step') is not None:
        step = params['sweep']['step']
    if step is None or params.get('mode') not in MASKED_MODES+('nominal',):
        return None
    if params.get('mode') == 'nominal' and not params.get('sweep'):
        return None
    clears = [t for t in range(len(phases)) if phases[t].endswith('/clear') and (t == 0 or phases[t-1] != phases[t])]
    start = max([t for t in clears if t <= step], default=0)
    end = min([t for t in clears if t > step], default=control)
    return start, end


def episode_targets(job):
    root, ep = job
    root = Path(root)
    record = json.loads((root/'episodes'/ep['episode_id']/'record.json').read_text())
    meta = json.loads((root/record['metadata']).read_text())
    with np.load(root/record['observations']) as f:
        clean = f['policy_actions']
    with np.load(root/record['privileged']) as f:
        phases = f['phases']
    control, n = int(meta['control_steps']), ep['length']
    m = min(control//STRIDE, n)
    actions = np.zeros((n, STRIDE*clean.shape[1]), np.float32)
    actions[:m] = clean[:m*STRIDE].reshape(m, -1)
    mask = np.zeros(n, bool)
    mask[:m] = True
    window = intervened_window(meta, phases, control)
    if window is not None:
        a, b = window
        blocks = np.arange(n)
        # a block [5k, 5k+5) overlapping [a, b) is masked
        mask &= ~((blocks*STRIDE+STRIDE > a) & (blocks*STRIDE < b))
    fails = [e['step'] for e in meta['events'] if e['event'] in FAIL]
    post = np.arange(n)*STRIDE >= (min(fails) if fails else 10**9)
    return actions, mask, post, ep['condition'], window


def build(path, workers=16):
    path = Path(path)
    index = json.loads((path/'index.json').read_text())
    episodes = index['episodes']
    jobs = [(e['root'], e) for e in episodes]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(episode_targets, jobs, chunksize=8))
    total = index['frames']
    actions = np.zeros((total, results[0][0].shape[1]), np.float32)
    mask, post = np.zeros(total, bool), np.zeros(total, bool)
    stats = defaultdict(lambda: dict(episodes=0, frames=0, labelled=0, masked_intervention=0, post_failure=0))
    for e, (a, m, p, cond, window) in zip(episodes, results):
        s, n = e['start'], e['length']
        actions[s:s+n], mask[s:s+n], post[s:s+n] = a, m, p
        st = stats[cond]
        st['episodes'] += 1
        st['frames'] += n
        st['labelled'] += int(m.sum())
        st['post_failure'] += int(p.sum())
        if window is not None:
            st['masked_intervention'] += int(np.sum((np.arange(n)*STRIDE+STRIDE > window[0]) &
                                                    (np.arange(n)*STRIDE < window[1])))
    np.save(path/'clean_actions.npy', actions)
    np.save(path/'action_mask.npy', mask)
    np.save(path/'post_failure.npy', post)
    (path/'policy_targets.json').write_text(json.dumps(stats, indent=1))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True, help='render_encode output folders')
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    for path in args.data:
        stats = build(path, args.workers)
        print(f'{path}:')
        print(f"  {'condition':42s} {'episodes':>8s} {'frames':>9s} {'labelled':>9s} {'masked':>8s} {'post-fail':>9s}")
        for cond, st in sorted(stats.items()):
            print(f"  {cond:42s} {st['episodes']:8d} {st['frames']:9d} {st['labelled']/st['frames']:9.1%} "
                  f"{st['masked_intervention']/st['frames']:8.1%} {st['post_failure']/st['frames']:9.1%}")


if __name__ == '__main__':
    main()
