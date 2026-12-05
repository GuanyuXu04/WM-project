"""Where do failures happen, and does the agent recover? For collected datasets (collect.py output,
manifest.json) and/or evaluation runs (planning_eval/RUN/report.json).

  first failure / all failures   share of failure events by boxes already placed when they happen.
                                 Use it to check that failure-injected data covers the placements
                                 where the policy itself fails.
  recovery (evaluation runs)     episodes grouped by boxes placed at their first failure:
                                   placed again    share whose tower later gets higher than that
                                   height gained   mean (highest tower after the first failure - boxes
                                                   placed at it)
                                 For runs with --block-log the tower height comes from the per-block
                                 privileged state (`placed`); otherwise from placement events, which
                                 miss e.g. a dropped box that lands on the tower.

  python -m assignment.training.subgoal.failure_table dataset/keyframes/fail-allpos \\
      kf-v2-min-900 kf-v3-min-900
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

FAIL = ('grasp_failure', 'drop', 'collapse', 'ground_fall', 'regrasp')
BLOCK = re.compile(r'\{"step": (\d+), "placed": (\d+)')


def tower_trace(path):
    """(steps, placed) arrays from a --block-log file, or None."""
    if not path.exists():
        return None
    rows = [BLOCK.match(line) for line in path.open()]
    rows = [(int(m[1]), int(m[2])) for m in rows if m]
    return np.array(rows).T if rows else None


def episodes(path):
    """(condition, events, max_placed or None, tower trace or None) per episode."""
    path = Path(path)
    if (path/'manifest.json').exists():
        for r in json.loads((path/'manifest.json').read_text())['episodes']:
            yield r['condition'], json.loads((path/r['metadata']).read_text())['events'], None, None
        return
    report = path/'report.json' if path.is_dir() else path
    if not report.exists():
        report = Path('planning_eval')/str(path)/'report.json'
    blocks = report.parent/'blocks'
    for e in json.loads(report.read_text())['episodes']:
        trace = tower_trace(blocks/f'scene_{e["scene_seed"]}_seed{e["sample_seed"]}.jsonl')
        yield 'planner', e['events'], e.get('max_placed'), trace


def table(path):
    first, every, by_condition, n, traced = Counter(), Counter(), defaultdict(Counter), 0, 0
    recovery, clean = defaultdict(list), []     # placed at first failure -> [(placed again, height gained)]
    for condition, events, max_placed, trace in episodes(path):
        n += 1
        traced += trace is not None
        events = sorted(events, key=lambda e: e['step'])
        if trace is not None:
            steps, height = trace
            placed_at = lambda s: int(height[max(np.searchsorted(steps, s, 'right')-1, 0)])
        else:
            placed_at = lambda s: sum(1 for e in events if e['event'] == 'placement' and e['step'] < s)
        k = None
        for ev in events:
            if ev['event'] in FAIL:
                p = min(placed_at(ev['step']), 4)
                every[p] += 1
                if k is None:
                    k, k_step = p, ev['step']
                    first[k] += 1
                    by_condition[condition][k] += 1
        if max_placed is None:
            continue
        if k is None:
            clean.append(max_placed)
            continue
        if trace is not None:
            after = height[steps >= k_step]
            best = int(after.max()) if len(after) else k
        else:
            best = max(max_placed, k)
        recovery[k].append((best > k, best-k))
    return n, traced, first, every, by_condition, recovery, clean


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('paths', nargs='+')
    p.add_argument('--by-condition', action='store_true')
    args = p.parse_args()
    head = ''.join(f'{f"{k} placed":>10s}' for k in range(5))
    for path in args.paths:
        n, traced, first, every, by_condition, recovery, clean = table(path)
        nf = sum(first.values())
        source = f', tower height from block logs ({traced}/{n})' if traced else ''
        print(f'\n{path}: {n} episodes, {nf} ({nf/max(n, 1):.0%}) with a failure{source}')
        print(f'  {"":28s}{head}')
        print(f'  {"first failure (share)":28s}' + ''.join(f'{first[k]/max(nf, 1):10.0%}' for k in range(5)))
        tot = sum(every.values())
        print(f'  {"all failures (share)":28s}' + ''.join(f'{every[k]/max(tot, 1):10.0%}' for k in range(5)))
        if args.by_condition:
            for cond, c in sorted(by_condition.items()):
                s = sum(c.values())
                print(f'  {cond[:28]:28s}' + ''.join(f'{c[k]/max(s, 1):10.0%}' for k in range(5)))
        if recovery or clean:
            print('  recovery after the first failure, by boxes placed when it happened:')
            print(f'  {"placed at 1st failure":>24s}{"episodes":>10s}{"placed again":>14s}{"height gained":>15s}')
            for k in range(5):
                r = recovery.get(k, [])
                if r:
                    a = np.array(r, float)
                    print(f'  {k:>24d}{len(r):>10d}{a[:, 0].mean():>14.0%}{a[:, 1].mean():>15.2f}')
            if clean:
                print(f'  {"no failure":>24s}{len(clean):>10d}{"":>14s}   max placed {np.mean(clean):.2f}')


if __name__ == '__main__':
    main()
