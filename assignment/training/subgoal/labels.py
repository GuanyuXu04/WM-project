"""Keyframes of scripted pick-and-place episodes, derived from recorded controller phases.

The scripted controller (`ScriptedStackPolicy`) labels every control step with
"object_<i>/<phase>". A keyframe is the observation right before a phase boundary
("about to ..."), plus two midpoints computed from privileged poses. Observation index s
means the state before executing action s, so keyframe s is "about to start phase P".

  type  name            observation index
  0     pre_descend     first step of `descend`      (hand above the box, about to descend)
  1     pre_close       first step of `close`        (hand around the box, about to close)
  2     pre_lift        first step of `lift`         (closed, about to lift)
  3     pre_transport   first step of `transport`    (lifted, about to transport)
  4     mid_transport   first `transport` step where the box has covered half its xy travel
  5     pre_lower       first step of `lower`        (above the tower, about to descend)
  6     pre_release     first step of `release`      (placed, about to open)
  7     pre_retreat     first step of `retreat`      (released, about to lift)
  8     pre_return      first step of `settle` after `retreat` or `failed_grasp` (lifted, about to return)
  9     mid_return      first `approach` step where the hand has covered half its xy travel

Failures need no special rule: a drop runs failed_grasp -> settle (pre_return) -> recovery
approach (mid_return) -> descend above the dropped box at its new position (pre_descend).
"""
from dataclasses import dataclass
import hashlib

import numpy as np

TYPES = ('pre_descend', 'pre_close', 'pre_lift', 'pre_transport', 'mid_transport',
         'pre_lower', 'pre_release', 'pre_retreat', 'pre_return', 'mid_return')
STARTS = {'descend': 0, 'close': 1, 'lift': 2, 'transport': 3, 'lower': 5, 'release': 6, 'retreat': 7}
POST_FAILURE = 1     # keyframe at or after the episode's first failure (failed grasp, drop, bad placement)
FAILED_ATTEMPT = 2   # keyframe belongs to a pick-and-place attempt that ended in failure
MIN_TRAVEL_M = .05   # midpoints are skipped when the hand/box travels less than 5 cm


@dataclass
class Keyframe:
    step: int
    type: int
    object: int
    flags: int = 0


def gen_split(seed, val=10):
    """Generator train/val split of (train-split) scenes, independent of the course split."""
    bucket = int(hashlib.sha256(f'keyframe-gen-split-v1/{int(seed)}'.encode()).hexdigest(), 16) % 100
    return 'val' if bucket < val else 'train'


def segments(phases, control_steps):
    """Contiguous (object, phase, start, end) runs over the agent-controlled steps."""
    out, prev, start = [], None, 0
    labels = [str(p) for p in phases[:control_steps]]
    for t, label in enumerate(labels+[None]):
        if label != prev:
            if prev is not None:
                name, _, phase = prev.rpartition('/')
                obj = int(name.split('_')[-1]) if name.startswith('object_') else -1
                out.append((obj, phase, start, t))
            prev, start = label, t
    return out


def _midpoint(xy, start, end, target):
    """First step in [start, end) whose xy has covered half of |target - xy[start]|."""
    travel = np.linalg.norm(target-xy[start])
    if travel < MIN_TRAVEL_M:
        return None
    covered = np.linalg.norm(xy[start:end]-xy[start], axis=-1)
    hit = np.flatnonzero(covered >= .5*travel)
    return int(start+hit[0]) if len(hit) else None


def episode_keyframes(phases, hand_point, object_pose, control_steps, controller_events=()):
    """Ordered keyframes of one recorded scripted episode.

    phases: (T,) per-action labels; hand_point: (T+1, 3); object_pose: (T+1, N, 7).
    controller_events: metadata['controller_events'] (used to flag failed attempts).
    """
    segs = segments(phases, control_steps)
    keys = []
    for i, (obj, phase, start, end) in enumerate(segs):
        prev = segs[i-1][1] if i else None
        nxt = segs[i+1] if i+1 < len(segs) else None
        if phase in STARTS:
            keys.append(Keyframe(start, STARTS[phase], obj))
        if phase == 'transport' and nxt is not None and nxt[1] in ('lower', 'release'):
            xy = object_pose[:, obj, :2]
            mid = _midpoint(xy, start, end, xy[end])
            if mid is not None and mid > start:
                keys.append(Keyframe(mid, 4, obj))
        if phase == 'settle' and prev in ('retreat', 'failed_grasp'):
            keys.append(Keyframe(start, 8, obj))
        if phase == 'approach' and nxt is not None and nxt[1] == 'descend':
            xy = hand_point[:, :2]
            mid = _midpoint(xy, start, end, xy[end])
            if mid is not None and mid > start:
                keys.append(Keyframe(mid, 9, obj))
    keys.sort(key=lambda k: (k.step, k.type))
    # Failure bookkeeping: attempts start at each `clear` segment (one select -> clear per attempt).
    failure_steps = sorted([s for _, p, s, _ in segs if p == 'failed_grasp'] +
                           [int(e['step']) for e in controller_events or ()
                            if e.get('phase') in ('stop', 'recovery')])
    attempt_starts = [s for _, p, s, _ in segs if p == 'clear'] + [control_steps+1]
    failed_attempts = []
    for a, b in zip(attempt_starts[:-1], attempt_starts[1:]):
        if any(a <= f < b for f in failure_steps):
            failed_attempts.append((a, b))
    first_failure = failure_steps[0] if failure_steps else None
    for k in keys:
        if first_failure is not None and k.step >= first_failure:
            k.flags |= POST_FAILURE
        if any(a <= k.step < b for a, b in failed_attempts):
            k.flags |= FAILED_ATTEMPT
    return keys


def frame_targets(keys, n_frames, stride=5):
    """For block frame k (observation k*stride): index of the next keyframe strictly after it
    (-1 if none) and the time to it in blocks."""
    steps = np.array([k.step for k in keys], np.int64)
    obs = np.arange(n_frames)*stride
    nxt = np.searchsorted(steps, obs, side='right')
    valid = nxt < len(steps)
    index = np.where(valid, nxt, -1)
    tau = np.where(valid, (steps[np.minimum(nxt, len(steps)-1)]-obs)/stride if len(steps) else 0., np.nan)
    return index.astype(np.int32), tau.astype(np.float32)


def held_objects(truth):
    """(T+1,) index of the box lifted in the hand (-1 if none), from privileged arrays."""
    from assignment.training.data.signals import LIFT_CLEARANCE_M
    resting = (truth['object_table_contacts'] > 0) | (truth['object_contacts'].sum(-1) > 0)
    lifted = (truth['object_hand_contacts'] > 0) & ~resting & (truth['object_bounds'][:, :, 0, 2] > LIFT_CLEARANCE_M)
    held = np.where(lifted.any(-1), lifted.argmax(-1), -1)
    return held.astype(np.int8)
