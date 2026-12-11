"""Decision classes for the two-stage subgoal generator (model B) and the deployment-side latent layer.

A decision is the kf8 keyframe type plus, for the three grasp-phase types, the target box by position
(z barely carries box identity, MEMO F15): its starting slot 0-3 while it rests there, or 4 = off its slot.
Carry and place types need no target (the box in the hand, or the one just placed): 3 x 5 + 5 = 20 classes.

LatentLayer replays rules v3.1's latent progress (rules._latent_switch, MEMO F23 / F24) on these classes at
deployment, from the classifier's state-only class and the agent's own subgoal distance d = ||z - goal||^2 /
gap2 of the previous block: a reached (d < reach) or converged target advances to its next keyframe, latched
while the classifier is one stage behind; no progress far away backs off one keyframe in a grasp phase; other
changes follow the rules' hysteresis (forward at once, backward after 2 consecutive blocks).
"""
import numpy as np

from assignment.training.subgoal.labels import TYPES

GRASP = ('pre_descend', 'pre_close', 'pre_lift')
CARRY = ('pre_transport', 'pre_lower', 'pre_release', 'pre_retreat', 'pre_return')
KEPT = GRASP+CARRY                       # rules.KEPT order
OFF_SLOT = 4
CLASSES = [(t, k) for t in GRASP for k in range(OFF_SLOT+1)]+[(t, None) for t in CARRY]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)
NAMES = [t if k is None else f'{t}/{"off" if k == OFF_SLOT else f"slot{k}"}' for t, k in CLASSES]
STAGE = {t: i for i, t in enumerate(KEPT)}
NEXT = dict(zip(KEPT[:-1], KEPT[1:]))
BACKOFF = dict(pre_close='pre_descend', pre_lift='pre_close', pre_transport='pre_close')
GOAL_XY = np.array([.16, 0.])


def target_slots(qpos, first):
    """(F, 4) per box: its starting slot (0 front -y, 1 front +y, 2 back -y, 3 back +y) while it rests within
    3 cm of its start on the table, else OFF_SLOT. qpos (F, 53) (box b at 25 + 7b), first (F,) the row of each
    frame's episode start."""
    boxes = np.stack([qpos[:, 25+7*b:28+7*b] for b in range(4)], 1)
    start = boxes[first, :, :2]
    slot = (start[:, :, 0] < -.25).astype(np.int64)*2+(start[:, :, 1] > 0).astype(np.int64)
    at = (np.linalg.norm(boxes[:, :, :2]-start, axis=-1) < .03) & (boxes[:, :, 2] < .07) & \
        (np.linalg.norm(boxes[:, :, :2]-GOAL_XY, axis=-1) > .06)
    return np.where(at, slot, OFF_SLOT)


def decision_classes(type_ids, box, qpos=None, first=None):
    """Class id per frame from labels.TYPES ids and box ids. Without qpos the target is the box id (box b starts
    in slot b in the varied-box scenes)."""
    type_ids, box = np.asarray(type_ids, np.int64), np.asarray(box, np.int64)
    names = np.asarray(TYPES)[type_ids]
    tgt = np.clip(box, 0, OFF_SLOT) if qpos is None else target_slots(np.asarray(qpos), np.asarray(first))[
        np.arange(len(box)), np.clip(box, 0, 3)]
    out = np.full(len(box), -1, np.int64)
    for t in GRASP:
        m = names == t
        out[m] = CLASS_ID[(t, 0)]+tgt[m]
    for t in CARRY:
        out[names == t] = CLASS_ID[(t, None)]
    if (out < 0).any():
        raise ValueError(f'types outside the kf8 set: {sorted(set(names[out < 0]))}')
    return out


def _next(c):
    t, k = CLASSES[c]
    n = NEXT.get(t)
    if n is None:
        return None
    return CLASS_ID[(n, k if n in GRASP else None)]


def _backoff(c, slot):
    t, k = CLASSES[c]
    k = k if k is not None else slot
    if t not in BACKOFF or k is None:
        return None
    return CLASS_ID[(BACKOFF[t], k)]


def _same_target(a, b):
    ka, kb = CLASSES[a][1], CLASSES[b][1]
    return ka is None or kb is None or ka == kb


def _forward(new, old):
    tn, to = CLASSES[new][0], CLASSES[old][0]
    return STAGE[tn] > STAGE[to] or (to == 'pre_return' and tn == 'pre_descend')


class LatentLayer:
    """Per-episode decision memory for the agent (see the module docstring). choose(raw, d) -> emitted class."""

    def __init__(self, reach=.03, converge=.15, progress=.005, converge_blocks=3, watchdog=15):
        self.reach, self.converge, self.progress = reach, converge, progress
        self.converge_blocks, self.watchdog = converge_blocks, watchdog
        self.reset()

    def reset(self):
        self.prev = self.latch = self.target = self.back = self.slot = None
        self.hist, self.no_progress, self.rule = [], 0, 'raw'

    def choose(self, raw, d=None):
        raw = int(raw)
        if CLASSES[raw][1] is not None:
            self.slot = CLASSES[raw][1]
        prev, emit, rule = self.prev, None, 'raw'
        if prev is not None and d is not None:
            if prev != self.target:
                self.target, self.hist, self.no_progress = prev, [], 0
            self.no_progress = 0 if not self.hist or d < min(self.hist)-self.progress else self.no_progress+1
            self.hist.append(float(d))
            converged = self.no_progress >= self.converge_blocks and d < self.converge
            if self.latch is not None:
                kind, lt = self.latch
                ds = STAGE[CLASSES[raw][0]]-STAGE[CLASSES[lt][0]]
                if kind == 'advance':
                    hold = _same_target(raw, lt) and ds == -1
                else:
                    hold = _same_target(raw, lt) and ds == 1 and prev == lt and not (d < self.reach or converged)
                if hold:
                    emit, rule = lt, 'latched'
                else:
                    self.latch = None
            if emit is None and raw == prev:
                pt = CLASSES[prev][0]
                # pre_lift: its target is the live hand once gripped (d ~ 0), pre_release: 2 cm of wrist error is
                # d ~ 0.03, pre_return: the next box is the classifier's call
                reached = d < self.reach and pt not in ('pre_lift', 'pre_release', 'pre_return')
                if (reached or converged) and pt != 'pre_return':
                    nxt = _next(prev)
                    if nxt is not None:
                        self.latch = ('advance', nxt)
                        emit, rule = nxt, 'reached' if reached else 'converged'
                elif self.no_progress >= self.watchdog and d >= self.converge:
                    back = _backoff(prev, self.slot)
                    if back is not None:
                        self.latch = ('backoff', back)
                        emit, rule = back, 'backoff'
        if emit is None:
            if prev is None or raw == prev or _forward(raw, prev):
                emit, self.back = raw, None
            else:
                count = self.back[1]+1 if self.back is not None and self.back[0] == raw else 1
                self.back = (raw, count)
                if count >= 2:
                    emit, self.back = raw, None
                else:
                    emit, rule = prev, 'held_back'
        else:
            self.back = None
        self.prev, self.rule = emit, rule
        return emit
