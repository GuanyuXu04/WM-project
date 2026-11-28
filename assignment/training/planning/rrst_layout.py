"""Torch-free subgoal-layout utilities shared by RRST data collection (simulation workers) and models.

Kept separate from rrst_model.py so simulation worker processes never import torch (~0.5 GB RSS each).
"""
from dataclasses import dataclass

import numpy as np

ROLE_PRE_GRASP = 0
ROLE_CARRY_START = 1
ROLE_CARRY_MID = 2
ROLE_CARRY_END = 3
ROLE_POST_PLACE = 4
NUM_ROLES = 5
NUM_STAGES = 4


@dataclass
class SubgoalLayout:
    """Structural coordinates of an every-N subgoal sequence G^(0) of length M."""
    stage_id: np.ndarray        # (M,) int64 in 0..3
    role_id: np.ndarray         # (M,) int64 in 0..4
    rel_pos: np.ndarray         # (M,) float32 in [0, 1] within each stage
    hold_mask: np.ndarray       # (M,) bool
    stage_entry: np.ndarray     # (4,) int64 first subgoal index of each stage
    stage_carry_start: np.ndarray  # (4,) int64 first held index of each stage
    stage_carry_end: np.ndarray    # (4,) int64 last held index of each stage
    stage_end: np.ndarray       # (4,) int64 last subgoal index belonging to each stage


def find_hold_stretches(gh, count_probs=None, n_stages=NUM_STAGES):
    """Extract 4 contiguous held stretches [(h0, h1), ...] from boolean holding list gh."""
    gh = [bool(x) for x in gh]
    n = len(gh)
    stretches = []
    j = 0
    while j < n:
        if gh[j]:
            j0 = j
            while j + 1 < n and gh[j + 1]:
                j += 1
            stretches.append((j0, j))
        j += 1
    if not stretches:
        # Degenerate fallback: split evenly into n_stages
        edges = np.linspace(0, n, n_stages + 1, dtype=int)
        return [(int(edges[s]), max(int(edges[s]), int(edges[s + 1]) - 1)) for s in range(n_stages)]
    if len(stretches) != n_stages and count_probs is not None:
        cp = np.asarray(count_probs)
        by_k = {}
        for j0, j1 in stretches:
            k = int(cp[j0:j1 + 1].mean(0).argmax())
            k = min(max(k, 0), n_stages - 1)
            if k not in by_k or j0 > by_k.get(k - 1, (j0,))[0]:
                by_k[k] = (j0, j1)
        picked = []
        for k in range(n_stages):
            cand = by_k.get(k, stretches[min(k, len(stretches) - 1)])
            if picked and cand[0] <= picked[-1][0]:
                cand = next((s for s in stretches if s[0] > picked[-1][0]), picked[-1])
            if not picked or cand[0] > picked[-1][0]:
                picked.append(cand)
        stretches = picked
    while len(stretches) < n_stages:
        stretches.append(stretches[-1])
    if len(stretches) > n_stages:
        stretches = stretches[:n_stages]
    return stretches


def decompose_subgoals(gh, count_probs=None):
    """Assign each subgoal j in 0..M-1 its (stage_id, role_id, rel_pos) and stage boundaries."""
    gh_bool = np.asarray(gh, dtype=bool)
    m_len = len(gh_bool)
    stretches = find_hold_stretches(gh_bool, count_probs, NUM_STAGES)

    # Stage s starts at max(0, h0_s - 1) if that frame is unheld and after previous carry_end,
    # except stage 0 always starts at 0.
    entries = [0]
    for s in range(1, NUM_STAGES):
        prev_h1 = stretches[s - 1][1]
        h0_s = stretches[s][0]
        # Reserve one pre_grasp frame right before h0_s whenever available after prev_h1 + 1
        if h0_s - 1 > prev_h1 + 1:
            entries.append(h0_s - 1)
        elif h0_s > prev_h1:
            entries.append(h0_s if gh_bool[h0_s - 1] else h0_s - 1)
        else:
            entries.append(min(h0_s, m_len - 1))
    ends = [max(entries[s], entries[s + 1] - 1) for s in range(NUM_STAGES - 1)] + [m_len - 1]

    stage_id = np.zeros(m_len, dtype=np.int64)
    role_id = np.full(m_len, ROLE_POST_PLACE, dtype=np.int64)
    rel_pos = np.zeros(m_len, dtype=np.float32)

    for s in range(NUM_STAGES):
        a, b = entries[s], ends[s]
        h0, h1 = stretches[s]
        span = max(1, b - a)
        for j in range(a, b + 1):
            stage_id[j] = s
            rel_pos[j] = float(j - a) / float(span)
            if j < h0:
                role_id[j] = ROLE_PRE_GRASP
            elif j <= h1:
                if j == h1:
                    role_id[j] = ROLE_CARRY_END
                elif j == h0:
                    role_id[j] = ROLE_CARRY_START
                else:
                    role_id[j] = ROLE_CARRY_MID
            else:
                role_id[j] = ROLE_POST_PLACE

    return SubgoalLayout(
        stage_id=stage_id,
        role_id=role_id,
        rel_pos=rel_pos,
        hold_mask=gh_bool,
        stage_entry=np.asarray(entries, dtype=np.int64),
        stage_carry_start=np.asarray([s[0] for s in stretches], dtype=np.int64),
        stage_carry_end=np.asarray([s[1] for s in stretches], dtype=np.int64),
        stage_end=np.asarray(ends, dtype=np.int64),
    )
