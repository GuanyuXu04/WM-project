"""Summarise the planner's candidate choices from report.json select_trace (agent._log_select).

Usage: python scripts/select_stats.py planning_eval/RUN [planning_eval/RUN2 ...] [--still 0.25]
"""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('runs', nargs='+', type=Path)
p.add_argument('--still', type=float, default=.25,
               help='a chosen chunk is "near no-motion" if max_h ||z_hat_h - z||^2 / gap_m < this')
args = p.parse_args()

rows = []
for run in args.runs:
    for e in json.loads((run / 'report.json').read_text())['episodes']:
        rows += [r + [e['max_placed']] for r in e.get('select_trace', [])]
if not rows:
    raise SystemExit('no select_trace in these runs (needs a run made after _log_select was added)')
R = np.array([r[:10]+r[-1:] for r in rows], float)
j_off, h_star, ratio, mot, mot_med, rank, reach_sel, reach_any, placed = R[:, 2:].T
stage = np.array([r[10:16] for r in rows if len(r) == 17], float)
n = len(R)
print(f'{n} planning steps from {len(args.runs)} run(s)')
print(f'chosen min attained at: current subgoal {np.mean(j_off == 0):.2f}, next {np.mean(j_off == 1):.2f}, '
      f'further {np.mean(j_off >= 2):.2f}   | at h=0 {np.mean(h_star == 0):.2f}, h=15 {np.mean(h_star == 15):.2f}')
print(f'near no-motion chosen (motion < {args.still}): {np.mean(mot < args.still):.2f}   '
      f'(candidates median motion < {args.still}: {np.mean(mot_med < args.still):.2f})')
print(f'motion rank of chosen (0 = stillest of the candidates): mean {rank.mean():.2f}, '
      f'stillest-quarter {np.mean(rank < .25):.2f}, most-moving-quarter {np.mean(rank >= .75):.2f}')
print(f'WM thinks the chosen chunk reaches (ratio < tau): no subgoal {np.mean(reach_sel < 0):.2f}, '
      f'current {np.mean(reach_sel == 0):.2f}, a later one {np.mean(reach_sel >= 1):.2f}')
print(f'...some candidate reaches a later subgoal: {np.mean(reach_any >= 1):.2f}; chosen is not the one '
      f'reaching furthest: {np.mean(reach_sel < reach_any):.2f}')
if len(stage):
    s0, dd_sel, dd_min, drop_frac, g_sel, g_max = stage.T
    held = s0 % 2 > .5  # real stage says a box is in hand
    print(f'stage diagnostics on {len(stage)} steps ({held.mean():.2f} with a box in hand):')
    print(f'  some candidate imagines a drop (drawdown > .5): {np.mean(drop_frac > 0):.2f}   all of them: {np.mean(drop_frac == 1):.2f}')
    print(f'  chosen imagines a drop: {np.mean(dd_sel > .5):.2f}   ...while a no-drop candidate existed: '
          f'{np.mean((dd_sel > .5) & (dd_min < .5)):.2f}   (in hand: {np.mean(((dd_sel > .5) & (dd_min < .5))[held]):.2f})')
    print(f'  chosen gain {g_sel.mean():.2f} vs best available {g_max.mean():.2f}')
for k in range(5):
    s = placed == k
    if s.any():
        print(f'  episodes peaking at {k} boxes: still {np.mean(mot[s] < args.still):.2f}  '
              f'rank {rank[s].mean():.2f}  reach-later {np.mean(reach_sel[s] >= 1):.2f}')
