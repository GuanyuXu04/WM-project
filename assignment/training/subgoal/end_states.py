"""Why episodes end with fewer than 4 boxes: the boxes left off the tower, tall boxes lying on the table, and
time the rule subgoaler spent idle in 'done' (needs --block-log).

  python -m assignment.training.subgoal.end_states RUN [RUN ...]

Per run, over episodes with final count < 4:
  - state of the boxes left off the tower at the end: on the floor / off the table, a tall box lying on its
    side on the table, upright on the table, other (leaning, on another box);
  - episodes where a tall box lies on the table at the end, and how it got there (from the rule events in the
    10 blocks before it came to rest: drop, collapse, else knocked over on the table);
  - episodes that end idle in the rule's terminal 'done' with fewer than 4 on the tower, and for how long.
With rules v2 (tipped boxes re-grasped) it also counts the 'tipped' events and how many of those boxes were
on the tower later in the episode. Box states come from the block log (AABB centres): a tall box (rest
centre height > 35 mm) whose centre is within 6 mm of the side half-length lies on its side."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

TABLE_HALF = (.40, .30)
HORIZON = 1795


def box_state(b, first, row, side=.0275):
    x, y, z = row['boxes'][b]
    rest = first['boxes'][b][2]
    if b in row['ground'] or abs(x) > TABLE_HALF[0] or abs(y) > TABLE_HALF[1] or z < -.01:
        return 'floor/off-table'
    if rest > .035 and abs(z-side) < .006:
        return 'tall lying'
    if abs(z-rest) < .006:
        return 'upright'
    return 'other'


def episode(rows):
    """dict of the end state of one block log."""
    first, last = rows[0], rows[-1]
    out = [b for b in range(len(last['boxes'])) if b not in last['tower']]
    states = {b: box_state(b, first, last) for b in out}
    lying = []
    for b in (b for b, s in states.items() if s == 'tall lying'):
        k = next(i for i in range(len(rows)) if all(box_state(b, first, r) == 'tall lying' for r in rows[i:]))
        ev = [e['event'] for r in rows[max(0, k-10):k+2] for e in r.get('rule', {}).get('events', []) if e['box'] == b]
        how = 'drop' if 'drop' in ev else 'collapse' if 'collapse' in ev else 'knocked over' if 'rule' in last else '?'
        lying.append(dict(box=b, how=how, left=HORIZON-rows[k]['step']))
    idle = None
    for r in rows:
        done = r.get('rule', {}).get('rule', '').startswith('done') and len(r['tower']) < len(r['boxes'])
        idle = (idle if idle is not None else r['step']) if done else None
    tipped = [(i, e['box']) for i, r in enumerate(rows) for e in r.get('rule', {}).get('events', [])
              if e['event'] == 'tipped']
    placed_later = sum(any(b in r['tower'] for r in rows[i:]) for i, b in tipped)
    return dict(n=len(first['boxes']), states=states, lying=lying, idle=None if idle is None else HORIZON-idle,
                tipped=len(tipped), tipped_placed=placed_later)


def summarize(run):
    run = Path(run)
    run = run if run.exists() else Path('planning_eval')/run
    report = {f"scene_{e['scene_seed']}_seed{e['sample_seed']}": e
              for e in json.loads((run/'report.json').read_text())['episodes']}
    c, states, how, idle, left = Counter(), Counter(), Counter(), [], []
    for f in sorted((run/'blocks').glob('*.jsonl')):
        e = report.get(f.stem)
        if e is None:
            continue
        ep = episode([json.loads(line) for line in f.open()])
        c['episodes'] += 1
        c['tipped events'] += ep['tipped']
        c['tipped boxes on the tower later'] += ep['tipped_placed']
        if e['final_count'] >= ep['n']:
            continue
        c['final < 4'] += 1
        c['final < 4, max < 4'] += e['max_placed'] < 4
        states.update(ep['states'].values())
        if ep['lying']:
            c['tall box lying on the table'] += 1
            c['tall box lying on the table, max < 4'] += e['max_placed'] < 4
            how.update(x['how'] for x in ep['lying'])
            left += [x['left'] for x in ep['lying']]
        if ep['idle'] is not None:
            c['idle in rule "done"'] += 1
            idle.append(ep['idle'])
    print(f'\n=== {run}')
    for k in ('episodes', 'final < 4', 'final < 4, max < 4', 'tall box lying on the table',
              'tall box lying on the table, max < 4', 'idle in rule "done"', 'tipped events',
              'tipped boxes on the tower later'):
        print(f'  {k:38s} {c[k]}')
    print(f'  boxes off the tower at the end (final < 4): {dict(states)}')
    if how:
        print(f'  how the lying tall boxes got there: {dict(how)}; steps left when they came to rest: '
              f'median {np.median(left):.0f}, >= 400: {sum(x >= 400 for x in left)} of {len(left)}')
    if idle:
        print(f'  steps idle in "done": median {np.median(idle):.0f} (p25 {np.percentile(idle, 25):.0f}, '
              f'p75 {np.percentile(idle, 75):.0f})')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', help='planning_eval run names or folders')
    for run in p.parse_args().runs:
        summarize(run)


if __name__ == '__main__':
    main()
