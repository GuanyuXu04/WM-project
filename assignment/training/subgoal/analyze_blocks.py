"""How often is a keyframe subgoal physically wrong? Reads the per-block logs of evaluate.py runs
(--kind keyframe --block-log, with the readout loaded) and checks each block's generated subgoal
against the privileged sim state, before and after the episode's first failure event.

Checks (thresholds from scripted data: during descend/close the grasp point sits at a fixed offset
from the target box with residual p99 1.4 cm, so > 3 cm is off the box):
  wrong_place    type says "descending onto / closing on a box" (pre_close, pre_lift) but the hand
                 is > 3 cm from every free box (the policy is over empty table)
  goal_off_box   subgoal is "above / at / grasping a box" (pre_descend, pre_close, pre_lift) but its
                 read-out hand position is > 3 cm from every free box
  phantom_grasp  type says "box grasped, lifting" (pre_transport) but nothing is touched or held
  phantom_carry  type says "carrying / lowering / placing" but nothing is held
  missed_carry   a box is lifted in the hand but the type says "going to / at a box" or "returning"
  any            any of the above
Perception (readout of the current latent vs truth): touch / held accuracy, hand error.
Stuck: an episode with >= 10 consecutive 'any' blocks (5 s) somewhere.

  python -m assignment.training.subgoal.analyze_blocks planning_eval/diag-kf-v2-10t-min-64 [more runs]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FAIL = ('grasp_failure', 'drop', 'collapse', 'ground_fall', 'regrasp')
GRASP_OFFSET = np.array([.0062, .0354])   # mean (grasp point - box centre) xy while descending/closing, scripted
OFF_BOX_M = .03
CHECKS = ('wrong_place', 'goal_off_box', 'phantom_grasp', 'phantom_carry', 'missed_carry', 'any')
STUCK_BLOCKS = 10


def nearest_free(xy, b):
    held, tower = set(b['held']), set(b['tower'])
    free = [p[:2] for i, p in enumerate(b['boxes']) if i not in held and i not in tower]
    if not free:
        return None
    return float(np.linalg.norm(np.asarray(free)-(np.asarray(xy[:2])-GRASP_OFFSET), axis=1).min())


def check(b):
    t, held, touched = b['type'], bool(b['held']), bool(b['touched'])
    d_now = nearest_free(b['hand'], b)
    d_goal = nearest_free(b['goal_hand'], b) if 'goal_hand' in b else None
    out = dict(wrong_place=t in ('pre_close', 'pre_lift') and d_now is not None and d_now > OFF_BOX_M,
               goal_off_box=t in ('pre_descend', 'pre_close', 'pre_lift') and d_goal is not None and d_goal > OFF_BOX_M,
               phantom_grasp=t == 'pre_transport' and not held and not touched,
               phantom_carry=t in ('mid_transport', 'pre_lower', 'pre_release') and not held,
               missed_carry=held and t in ('pre_descend', 'pre_close', 'pre_return', 'mid_return'))
    out['any'] = any(out.values())
    return out


def analyze(run):
    run = Path(run)
    report = json.loads((run/'report.json').read_text())
    first_fail = {}
    for ep in report['episodes']:
        steps = [e['step'] for e in ep['events'] if e['event'] in FAIL]
        first_fail[(ep['scene_seed'], ep['sample_seed'])] = min(steps) if steps else None
    counts = {seg: defaultdict(float) for seg in ('all', 'before', 'after')}
    perception = {seg: defaultdict(list) for seg in ('all', 'before', 'after')}
    episodes = stuck = with_fail = 0
    for path in sorted((run/'blocks').glob('scene_*_seed*.jsonl')):
        scene, seed = path.stem.split('_')[1], path.stem.split('seed')[-1]
        key = (int(scene), int(seed))
        if key not in first_fail:
            continue
        blocks = [json.loads(line) for line in path.read_text().splitlines() if line]
        if not blocks or 'hand' not in blocks[0]:
            continue
        episodes += 1
        with_fail += first_fail[key] is not None
        streak = longest = 0
        for b in blocks:
            seg = 'after' if first_fail[key] is not None and b['step'] >= first_fail[key] else 'before'
            c = check(b)
            streak = streak+1 if c['any'] else 0
            longest = max(longest, streak)
            for s in ('all', seg):
                counts[s]['blocks'] += 1
                for k in CHECKS:
                    counts[s][k] += c[k]
                if 'now_touch' in b:
                    perception[s]['touch_ok'].append((b['now_touch'] > .5) == bool(b['touched']))
                    perception[s]['held_ok'].append((b['now_held'] > .5) == bool(b['held']))
                    perception[s]['hand_cm'].append(float(np.linalg.norm(np.subtract(b['now_hand'], b['hand'])))*100)
        stuck += longest >= STUCK_BLOCKS
    return dict(run=str(run), episodes=episodes, with_failure=with_fail, stuck=stuck, counts=counts, perception=perception)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    args = p.parse_args()
    for run in args.runs:
        r = analyze(run)
        if not r['episodes']:
            print(f'{run}: no block logs with positions (run evaluate.py with --block-log)')
            continue
        print(f"\n=== {r['run']}: {r['episodes']} episodes, {r['with_failure']} with a failure event, "
              f"{r['stuck']} ({r['stuck']/r['episodes']:.0%}) stuck >= {STUCK_BLOCKS} blocks on a wrong subgoal")
        print(f"{'share of blocks':16s}" + ''.join(f'{s:>18s}' for s in ('all', 'before failure', 'after failure')))
        c = r['counts']
        print(f"{'blocks':16s}" + ''.join(f"{int(c[s]['blocks']):>18d}" for s in ('all', 'before', 'after')))
        for k in CHECKS:
            print(f'{k:16s}' + ''.join(f"{c[s][k]/max(c[s]['blocks'], 1):>18.3f}" for s in ('all', 'before', 'after')))
        q = r['perception']
        if q['all']['touch_ok']:
            print('latent readout vs truth:')
            for k, f in (('touch_ok', np.mean), ('held_ok', np.mean), ('hand_cm', np.median)):
                label = {'touch_ok': 'touch acc', 'held_ok': 'held acc', 'hand_cm': 'hand err cm (med)'}[k]
                print(f'  {label:14s}' + ''.join(f'{f(q[s][k]) if q[s][k] else float("nan"):>18.3f}'
                                                 for s in ('all', 'before', 'after')))


if __name__ == '__main__':
    main()
