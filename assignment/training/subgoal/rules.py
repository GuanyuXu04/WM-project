"""Privileged rule subgoaler: the next two keyframes from the physical state, and their images.

Used only for labels, data collection and oracle evaluation (never at test time). Every block it
re-derives the phase of the pick-and-place cycle from the privileged state, so a label depends only on
what the scene looks like (the subgoal generator must learn it from images): there are no retry
counters or latched pointers, only short hysteresis (a forward transition is immediate, a backward one
needs 2 consecutive blocks; thresholds have entry/exit bands). Recovery from a drop, failed grasp,
collapse or crooked placement falls out of re-evaluating the state.

Keyframe types are labels.py's (same meaning as the scripted keyframes), without the two midpoints:
  pre_descend  hand above the box at clearance, open       pre_lower    box above the tower at clearance
  pre_close    hand around the box at grasp height, open   pre_release  box on the tower, hand closed
  pre_lift     hand closed on the box                      pre_retreat  box on the tower, hand open
  pre_transport box lifted to clearance (source xy)         pre_return   hand raised (clearance + 4 cm), open

Per block (priorities, first match wins; P = debounced predicates, >= 3 of the last 5 control steps):
  0  every box placed (tower or pending) or lost          -> pre_return (terminal; g2 invalid)
     lost = on the floor, off the table, or tipped where it cannot be re-grasped (not resting on the table,
     or touching a tower box). A tipped box resting on the table away from the tower is re-grasped after
     every upright box (Bands.retry_tipped; rules v1 skipped all tipped boxes).
  1  a box is held (lifted in the hand) or gripped off the tower: it is the active box
       xy within place band of the live tower top          -> pre_release -> pre_retreat
       box centre near clearance                           -> pre_lower   -> pre_release
       else                                                -> pre_transport -> pre_lower
     (a gripped box resting on the table: pre_lift until the fingers stop closing, then pre_transport)
  2  a box rests on the tower top (table in zone for the base) with the hand on it
       fingers not yet open                                -> pre_retreat -> pre_return
       open                                                -> pre_return  -> pre_descend(next)
     (release-type goals are never issued before support contact)
  3  hand touching a tower box, or low near the tower      -> pre_return -> pre_descend(next)
  4  active box = first in controller order (height, -mass) not placed/pending/lost, upright boxes before
     tipped ones
       wrist within ~1 cm of the grasp pose                -> pre_lift    -> pre_transport
       grasp point within ~1.5 cm xy and at/below clearance -> pre_close  -> pre_lift
       else                                                -> pre_descend -> pre_close
Variants (Bands; the defaults above are rules v2 = R2d):
  order   'controller' (height, -mass) | 'nearest' (box nearest the grasp point, a tie within order_tie m going
          to the smaller y) | 'short_nearest' (short boxes first, then nearest). Mass is invisible in the latent
          (MEMO F15); 'nearest' needs only the hand and box positions (F17).
  design  'kf8' (above) | 'pp4' approach, grasp (box lifted lift_kf), carry, place (box on the tower, hand open
          and raised raise_kf) | 'pp2' grasp, place. See pp_decision; they reuse the kf8 type names.
  switching  'v2' (above: contact grip + settled fingers, 7 mm grasp pose, support contact, fully open fingers) |
          'v3' every kf8 switch fires once its keyframe is reached, judged on geometry and finger closure, with a
          reopen exit for a hand closed beside the box (see raw_decision; MEMO F20). 'v3.1' = v3 + latent progress: a target reached in
          the encoder's latent (or as close as it gets) advances to its next keyframe, latched until the state
          test catches up; no progress far away backs off one keyframe (see _latent_switch; MEMO F23).
Targets follow FeedbackStackController (cube_pick/mixed_feedback.py): clearance = max(.18, top + h + .06)
for the box centre, wrist = p - R.center, return height clearance + .04; the place target is the live top
box. Closed-hand postures and box-in-hand offsets come from grasp_postures.json (the live ones while a box
is gripped). h is the box's height as it lies (its extent along the body axis closest to vertical): a tall
box on its side is grasped, carried and placed like a box of its side length, and stays on its side.

Synthesis (S1): a persistent scratch MjData per episode, mj_copyData from the live data, the hand / moved
box set to the target, kinematics only, rendered by the env's own 128 px renderer (same cameras, options
and lights as the observation). The live state is never touched; with no edits the image equals the
observation bit for bit (under --msaa 2).
"""
from collections import Counter
from dataclasses import dataclass, field, replace
import math

import numpy as np

from assignment.training.subgoal.labels import TYPES

KEPT = ('pre_descend', 'pre_close', 'pre_lift', 'pre_transport', 'pre_lower', 'pre_release', 'pre_retreat',
        'pre_return')
TID = {n: TYPES.index(n) for n in KEPT}
STAGE = {n: k for k, n in enumerate(KEPT)}
NEXT = dict(zip(KEPT[:-1], KEPT[1:]))
CLOSED_TYPES = ('pre_lift', 'pre_transport', 'pre_lower', 'pre_release')
GAP2 = 39.6                 # median squared latent gap between consecutive scripted keyframes (generator v2)
PENDING_STEPS = 20
STALL_BLOCKS = 40
TABLE_HALF = (.40, .30)
EVENTS = ('drop', 'grasp_fail', 'collapse', 'misplaced', 'hand_tower', 'lost', 'tipped', 'stall')
FAILURES = ('drop', 'grasp_fail', 'collapse', 'misplaced', 'lost', 'tipped')
POST_FAILURE, RECOVERY, NET_DRIVEN = 1, 2, 4      # flags bits (save-latents)
ORDERS = ('controller', 'nearest', 'short_nearest')
DESIGNS = ('kf8', 'pp4', 'pp2')
SWITCHING = ('v2', 'v3', 'v3.1')
BACKOFF = dict(pre_close='pre_descend', pre_lift='pre_close', pre_transport='pre_close')   # v3.1 watchdog
SHORT_M = .07               # 'short_nearest': a box lower than this as it lies is short (55 vs 85 mm)
# g2 after g1, per design ('pre_return' is followed by the first type of the next box, FIRST)
NEXT_BY = dict(kf8=NEXT, pp4=dict(pre_descend='pre_transport', pre_transport='pre_lower', pre_lower='pre_return'),
               pp2=dict(pre_transport='pre_return'))
FIRST = dict(kf8='pre_descend', pp4='pre_descend', pp2='pre_transport')


@dataclass
class Bands:
    """Thresholds (m, rad); pairs are (enter, stay): the tighter one enters a state, the looser keeps it."""
    grasp_xy: tuple = (.015, .025)       # grasp point over the box (pre_close)
    grasp_pose: tuple = (.007, .015)     # wrist at the grasp pose (pre_lift)
    place_xy: tuple = (.015, .025)       # held box over the tower top (pre_release)
    carry_z: tuple = (.010, .025)        # held box centre below clearance (pre_lower once within)
    return_low: tuple = (.040, .030)     # wrist below the return height (pre_return while low)
    near_tower_xy: float = .06           # grasp point near the tower top (rule 3)
    finger_open: float = .06             # mean |q - open| over flexion joints: fingers open
    finger_settle: float = .03           # max finger change over one block: fingers stopped closing
    tip_deg: float = 25.                 # a resting box tilted more than this is tipped
    retry_tipped: bool = True            # re-grasp tipped boxes resting on the table away from the tower, after
                                         # the upright ones (False: skip every tipped box as lost, as v1 did)
    debounce: tuple = (3, 5)             # predicate true in >= 3 of the last 5 control steps
    order: str = 'controller'            # next box: 'controller' = (height, -mass), the scripted controller's order;
                                         # 'nearest' = the table box nearest the grasp point, a tie (the two nearest
                                         # within order_tie) going to the smaller y; 'short_nearest' = short boxes
                                         # (as they lie) first, then 'nearest'. Upright boxes always before tipped.
    order_tie: float = .05               # m: distance difference below which the two nearest boxes tie
    design: str = 'kf8'                  # keyframes: 'kf8' the 8 types below; 'pp4' approach, grasp, carry, place;
                                         # 'pp2' grasp, place (see pp_decision)
    lift_kf: float = .03                 # pp grasp keyframe: box bottom this high above the table, hand closed
    raise_kf: float = .04                # pp place keyframe: open hand this far above its release pose
    switching: str = 'v2'                # kf8 switches: 'v2' contact and velocity tests (R2d); 'v3' every switch fires
                                         # when its keyframe is reached, judged on geometry and finger closure (F20)
    grasp_pose3: tuple = (.012, .02)     # v3: wrist at the grasp pose (pre_lift; v2 uses grasp_pose)
    closed: tuple = (.85, .70)           # v3: finger closure (0 open profile, 1 closed-on-box posture) counted as
                                         # closed; c0: carried boxes 0.84-0.95 at p5, v2's lift switch median 0.98
    opened: float = .5                   # v3: closure at or below this counts as released (v2's release median 0.26)
    set_down: tuple = (.006, .015)       # v3: box bottom this close above the tower top (and within place_xy[1] of it
                                         # in xy) counts as set down: release
    # v3.1 = v3 plus latent progress (MEMO F23): d = ||z - g1||^2 / gap2 of the target emitted last block, from the
    # encoder (the planner's own distance; at deployment the agent computes it from its own subgoal)
    reach_d: float = .03                 # d below this: the target is reached -> next keyframe (c0: the rule's own
                                         # switches sit at 0.013-0.028 median, 3+ blocks earlier at 0.16+)
    converge_d: float = .15              # no progress for converge_blocks and d below this: as close as it gets -> next
    progress_d: float = .005             # the best d must improve by this much to count as progress
    converge_blocks: int = 3
    watchdog_blocks: int = 15            # no progress this long with d >= converge_d: back off one keyframe (BACKOFF)

    def __post_init__(self):
        if self.order not in ORDERS:
            raise ValueError(f'Bands.order must be one of {ORDERS}, got {self.order!r}')
        if self.design not in DESIGNS:
            raise ValueError(f'Bands.design must be one of {DESIGNS}, got {self.design!r}')
        if self.switching not in SWITCHING:
            raise ValueError(f'Bands.switching must be one of {SWITCHING}, got {self.switching!r}')

    @classmethod
    def from_dict(cls, d):
        """Bands with the fields in d replaced (JSON lists become tuples); unknown keys are an error."""
        unknown = set(d or {})-set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f'unknown rules.Bands fields: {sorted(unknown)}')
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in (d or {}).items()})


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def flat_quat(q):
    """Yaw-only quaternion with the yaw of q (a box set down flat)."""
    R = _quat_mat(np.asarray(q, float))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])


def up_axis(q):
    """Index of the body axis closest to vertical."""
    return int(np.argmax(np.abs(_quat_mat(np.asarray(q, float))[2])))


def rest_quat(q):
    """q set down flat on the face it is closest to resting on: the body axis closest to vertical made
    exactly vertical by the smallest rotation. An upright box (body z up) gets flat_quat(q)."""
    q = np.asarray(q, float)
    R = _quat_mat(q)
    k = int(np.argmax(np.abs(R[2])))
    if k == 2:
        return flat_quat(q)
    a = R[:, k]*np.sign(R[2, k])                 # that axis in the world, pointing up
    v = np.array([a[1], -a[0], 0.])              # a x z: rotation axis taking a onto z
    s, c = float(np.linalg.norm(v)), float(a[2])
    if s < 1e-9:
        return q/np.linalg.norm(q)
    v /= s
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    M = (np.eye(3)+s*K+(1-c)*K@K)@R
    w = math.sqrt(max(0., 1+np.trace(M)))/2
    if w > 1e-6:
        out = np.array([w, (M[2, 1]-M[1, 2])/(4*w), (M[0, 2]-M[2, 0])/(4*w), (M[1, 0]-M[0, 1])/(4*w)])
    else:                                        # 180-degree rotation
        i = int(np.argmax(np.diag(M)))
        j, l = (i+1) % 3, (i+2) % 3
        x = math.sqrt(max(0., 1+M[i, i]-M[j, j]-M[l, l]))/2
        out = np.zeros(4)
        out[1+i], out[1+j], out[1+l] = x, (M[j, i]+M[i, j])/(4*x), (M[l, i]+M[i, l])/(4*x)
        out[0] = (M[l, j]-M[j, l])/(4*x)
    return out/np.linalg.norm(out)


@dataclass
class Scene:
    """Static per-episode information: box specs, controller order, grasp profiles, goal zone."""
    objects: list
    goal: np.ndarray
    half: float
    order: list
    profiles: list
    rotation: np.ndarray
    qids: np.ndarray
    object_qids: list
    finger_flex: np.ndarray
    postures: object = None
    bands: Bands = field(default_factory=Bands)

    @classmethod
    def from_env(cls, env, goal=None, half=None, postures=None, bands=None):
        from assignment.training.subgoal.grasp_postures import FLEX, grasp_profile
        objects = list(env.config.objects)
        order = sorted(range(len(objects)), key=lambda i: (objects[i].size[2], -objects[i].mass))
        goal = np.asarray(goal if goal is not None else (env.config.goal_x, env.config.goal_y), float)
        return cls(objects=objects, goal=goal, half=float(half if half is not None else env.config.goal_half_width),
                   order=order, profiles=[grasp_profile(env, i) for i in range(len(objects))],
                   rotation=np.asarray(env.rotation, float), qids=np.asarray(env.qids),
                   object_qids=list(env.object_qids),
                   finger_flex=np.array([n.endswith(FLEX) for n in env.joint_names[3:]]),
                   postures=postures, bands=bands or Bands())

    def height(self, b):
        return float(self.objects[b].size[2])

    def spec(self, b, height=None):
        """Box b's spec as it lies: a tall box on its side is posed like a box of its side length."""
        s = self.objects[b]
        if height is None or abs(height-s.size[2]) < 1e-6:
            return s
        return replace(s, size=(s.size[0], s.size[1], float(height)))

    def offset(self, b):
        """Grasp centre minus wrist (profile formula)."""
        return self.rotation@self.profiles[b]['center']

    def box_offset(self, b, kf_type, height=None):
        """Box centre minus wrist at keyframe kf_type (calibrated; profile formula as fallback); height: the
        box's height as it lies (None: upright)."""
        if self.postures is not None:
            o = self.postures.box_offset(self.spec(b, height), kf_type)
            if o is not None:
                return o
        return self.offset(b)

    def fingers(self, b, kf_type, height=None):
        if self.postures is not None:
            f = self.postures.fingers(self.spec(b, height), kf_type)
            if f is not None:
                return f
        return self.profiles[b]['closed' if kf_type in CLOSED_TYPES else 'open']

    def clearance(self, b, top, height=None):
        return max(.18, top+(self.height(b) if height is None else height)+.06)


@dataclass
class State:
    """Debounced predicates at one block (from privileged rows) plus the live hand configuration."""
    pose: np.ndarray            # (N, 7) live box poses
    bounds: np.ndarray          # (N, 2, 3)
    held: np.ndarray            # lifted in the hand
    grip: np.ndarray            # >= 2 hand parts incl. the thumb press the box
    touch: np.ndarray           # any hand contact (debounced)
    touch_now: np.ndarray
    members: np.ndarray         # support_tower membership (hand-agnostic), minus the box being placed
    official: np.ndarray        # signals.tower membership (hands-free, the evaluator's count)
    pending: np.ndarray         # resting on a tower box, hand left it <= PENDING_STEPS ago
    lost: np.ndarray            # ground contact, off the table, or tipped where it cannot be re-grasped
    tipped: np.ndarray          # tipped, resting on the table away from the tower: re-grasped after upright boxes
    height: np.ndarray          # (N,) height as it lies: size along the body axis closest to vertical
    on_support: np.ndarray      # the box being placed: top of the support tower with the hand on it
    placed: np.ndarray          # members | pending
    top: object                 # index of the highest placed box (None: empty zone)
    top_height: float           # its top face z (0: table)
    target_xy: np.ndarray       # place target: live top box xy, or the zone centre
    wrist: np.ndarray
    fingers: np.ndarray

    @property
    def count(self):
        """Boxes on the tower, hand-agnostic (the box being placed included): a drop means a collapse."""
        return int(self.placed.sum()+self.on_support.sum())


def _debounced(rows, fn, bands):
    k, n = bands.debounce
    last = rows[-n:]
    return np.stack([fn(r) for r in last]).sum(0) >= min(k, len(last))


def support_tower(row, goal_xy, half_width):
    """signals.tower without the hands-free requirement: the largest table-rooted support component in the
    goal zone. A box the hand rests on or grips stays in it, so touching the base does not empty the tower."""
    from assignment.training.data.signals import in_goal_zone
    free = row['object_ground_contacts'] == 0
    support = np.asarray(row['object_support']) > 0
    rooted = np.asarray(row['object_table_support']) & in_goal_zone(row['object_bounds'], goal_xy, half_width) & free
    todo = list(np.flatnonzero(rooted))
    while todo:
        for j in np.flatnonzero(support[todo.pop()] & free & ~rooted):
            rooted[j] = True
            todo.append(j)
    linked = support | support.T
    best, key = np.zeros_like(rooted), (0, 0.)
    seen = np.zeros_like(rooted)
    for start in np.flatnonzero(rooted):
        if seen[start]:
            continue
        comp, todo = np.zeros_like(rooted), [start]
        comp[start] = True
        while todo:
            for j in np.flatnonzero(linked[todo.pop()] & rooted & ~comp):
                comp[j] = True
                todo.append(j)
        seen |= comp
        k = (int(comp.sum()), float(row['object_bounds'][comp, 1, 2].max()))
        if k > key:
            best, key = comp, k
    return best


def predicates(rows, qpos, scene):
    """State of the scene from the last privileged rows (env.history or recorded arrays) and qpos (nq,)."""
    from assignment.training.data.signals import row_hand_parts, row_lifted, tower
    bands = scene.bands
    row = rows[-1]
    pose, bounds = np.asarray(row['object_pose']), np.asarray(row['object_bounds'])
    n = len(pose)

    def grip_fn(r):
        parts, thumb = row_hand_parts(r)
        return (parts >= 2) & thumb

    held = _debounced(rows, row_lifted, bands)
    grip = _debounced(rows, grip_fn, bands)
    touch = _debounced(rows, lambda r: r['object_hand_contacts'] > 0, bands)
    touch_now = row['object_hand_contacts'] > 0
    official = tower(row, scene.goal, scene.half)[0]
    ground = _debounced(rows, lambda r: r['object_ground_contacts'] > 0, bands)
    off_table = ((np.abs(pose[:, 0]) > TABLE_HALF[0]) | (np.abs(pose[:, 1]) > TABLE_HALF[1])
                 | (bounds[:, 0, 2] < -.02))
    cos_tip = math.cos(math.radians(bands.tip_deg))
    tipped = np.zeros(n, bool)
    height = np.zeros(n)
    for i in range(n):
        R = _quat_mat(pose[i, 3:])
        spec = scene.objects[i]
        upright = abs(R[2, 2]) if not math.isclose(spec.size[0], spec.size[2]) else np.abs(R[2]).max()
        tipped[i] = upright < cos_tip
        height[i] = spec.size[int(np.argmax(np.abs(R[2])))]
    contacts = np.asarray(row['object_contacts']) > 0
    support = np.asarray(row['object_support']) > 0
    recent = np.stack([r['object_hand_contacts'] > 0 for r in rows[-(PENDING_STEPS+1):]]).any(0)

    def on_box(i, js):
        """Box i rests on one of boxes js: an upward support, or contact with i above j and overlapping."""
        for j in js:
            if j == i:
                continue
            if support[j, i]:
                return True
            if contacts[i, j] and bounds[i, 0, 2] >= bounds[j, 1, 2]-.01 and \
                    np.linalg.norm(pose[i, :2]-pose[j, :2]) < .5*(scene.objects[i].size[0]+scene.objects[j].size[0]):
                return True
        return False

    members = support_tower(row, scene.goal, scene.half)
    tops = bounds[:, 1, 2]
    ids = np.flatnonzero(members)
    top_any = int(ids[np.argmax(tops[ids])]) if len(ids) else None
    placing = top_any if top_any is not None and (touch_now[top_any] or touch[top_any] or grip[top_any]) else None
    on_support = np.zeros(n, bool)
    if placing is not None:
        members[placing] = False
    member_ids = list(np.flatnonzero(members))
    pending = np.array([not members[i] and i != placing and not touch_now[i] and not held[i] and recent[i]
                        and on_box(i, member_ids) for i in range(n)])
    placed = members | pending
    placed_ids = np.flatnonzero(placed)
    top = int(placed_ids[np.argmax(tops[placed_ids])]) if len(placed_ids) else None
    if placing is None and top is not None:
        # resting on the top box (contact from above) with the hand on it, before the support registers
        hand_on = [i for i in range(n) if not placed[i] and (touch_now[i] or touch[i] or grip[i]) and on_box(i, [top])]
        placing = hand_on[0] if hand_on else None
    if placing is not None:
        on_support[placing] = True
    # tipped and free (not in the hand, not on the tower): re-grasp it if it rests on the table away from the
    # tower (touching a tower box it is wedged or leaning, and grasping it would pull the tower down)
    if bands.retry_tipped:
        down = tipped & ~held & ~grip & ~members & ~placed & ~on_support
        on_table = _debounced(rows, lambda r: r['object_table_contacts'] > 0, bands)
        near = _debounced(rows, lambda r: np.asarray(r['object_contacts']) > 0, bands)
        at_tower = near[:, placed | on_support].any(1)
        retry = down & on_table & ~at_tower & ~ground & ~off_table
        lost = ground | off_table | (down & ~retry)
    else:                                        # rules v1: every tipped box is lost
        retry = np.zeros(n, bool)
        lost = ground | off_table | (tipped & ~held & ~members & ~grip)
    top_height = float(tops[top]) if top is not None else 0.
    target_xy = pose[top, :2].copy() if top is not None else scene.goal.copy()
    qpos = np.asarray(qpos, float)
    return State(pose=pose, bounds=bounds, held=held, grip=grip, touch=touch, touch_now=touch_now, members=members,
                 official=official, pending=pending, lost=lost, tipped=retry, height=height, on_support=on_support,
                 placed=placed, top=top, top_height=top_height, target_xy=target_xy,
                 wrist=qpos[scene.qids[:3]].copy(), fingers=qpos[scene.qids[3:]].copy())


@dataclass
class Memory:
    """Per-episode memory: hysteresis and event bookkeeping only (never a phase pointer)."""
    prev: tuple = None          # emitted (type, box) of the last block
    back: tuple = None          # (type, box, count): a backward candidate waiting for confirmation
    fingers_prev: np.ndarray = None
    state_prev: State = None
    same_blocks: int = 0
    failed: bool = False
    troubled: set = field(default_factory=set)
    max_count: int = 0
    events: Counter = field(default_factory=Counter)
    reach_d: float = None       # v3.1: latent distance of the last emitted target (set by RuleSubgoaler.progress)
    d_target: tuple = None      # the target d_hist belongs to
    d_hist: list = field(default_factory=list)
    no_progress: int = 0        # blocks since the best d last improved by progress_d
    latch: tuple = None         # ('advance' | 'backoff', (type, box)) held against a state test one stage off


@dataclass
class Decision:
    type1: str
    box1: int
    type2: str
    box2: int
    valid2: bool
    rule: str
    events: list
    flags: int
    raw_type: str = None        # the state-only decision (raw_decision / pp_decision) before v3.1's latent layer
    raw_box: int = None         # and the hysteresis: what a frame-wise classifier should learn (the agent replays
                                # the memory-based layer at deployment)

    def record(self):
        return dict(type1=self.type1, box1=self.box1, type2=self.type2, box2=self.box2, valid2=self.valid2,
                    rule=self.rule, events=self.events, flags=self.flags, raw_type=self.raw_type,
                    raw_box=self.raw_box)


def _in(prev, types, box=None):
    return prev is not None and prev[0] in types and (box is None or prev[1] == box)


def _band(pair, staying):
    return pair[1] if staying else pair[0]


def grasp_distance(state, scene, b):
    """xy distance from the hand's grasp point (wrist + profile centre) to box b."""
    return float(np.linalg.norm(state.wrist[:2]+scene.offset(b)[:2]-state.pose[b, :2]))


def next_box(state, scene, exclude=()):
    """The next box to grasp among those not placed or lost, upright boxes before tipped ones, by Bands.order:
    'controller' the first in (height, -mass) order; 'nearest' the one nearest the grasp point (a tie within
    order_tie goes to the smaller y); 'short_nearest' short boxes (as they lie) first, then nearest."""
    order = scene.bands.order
    for tipped in (False, True):
        cand = [b for b in scene.order if b not in exclude and not state.placed[b] and not state.lost[b]
                and bool(state.tipped[b]) == tipped]
        if not cand:
            continue
        if order == 'controller':
            return cand[0]
        if order == 'short_nearest':
            cand = [b for b in cand if state.height[b] < SHORT_M] or cand
        d = np.array([grasp_distance(state, scene, b) for b in cand])
        k = np.argsort(d, kind='stable')
        if len(cand) > 1 and d[k[1]]-d[k[0]] < scene.bands.order_tie:
            a, c = cand[k[0]], cand[k[1]]
            return a if state.pose[a, 1] <= state.pose[c, 1] else c
        return cand[k[0]]
    return None


def fingers_open(state, scene, b):
    f = scene.finger_flex
    return float(np.abs(state.fingers[f]-scene.profiles[b]['open'][f]).mean()) < scene.bands.finger_open


def closure(state, scene, b):
    """Finger closure for box b: 0 = its open profile, 1 = its calibrated closed-on-box posture (least-squares
    projection over the flexion joints; above 1 = squeezing harder, or closed on nothing)."""
    f = scene.finger_flex
    o = np.asarray(scene.profiles[b]['open'], float)[f]
    d = np.asarray(scene.fingers(b, 'pre_lift', state.height[b]), float)[f]-o
    den = float(d@d)
    return float((state.fingers[f]-o)@d/den) if den > 1e-9 else 0.


def released(state, scene, b):
    """The hand has let go of box b: v2 fingers back at the open profile; v3 closure at or below Bands.opened."""
    if scene.bands.switching == 'v3':
        return closure(state, scene, b) <= scene.bands.opened
    return fingers_open(state, scene, b)


def return_height(state, scene, b, top_height=None):
    """Wrist z target of pre_return after handling box b (clearance of the tower top + 4 cm)."""
    top = state.top_height if top_height is None else top_height
    return max(.18, top+.06)+.04-scene.offset(b)[2]


def raw_decision(state, scene, memory):
    """(type, box, rule) before hysteresis. Bands.switching 'v3' changes four tests (MEMO F20), so that reaching a
    keyframe always fires its switch and every test is something the image shows:
      grasp pose      wrist within grasp_pose3 (1.2 cm) instead of grasp_pose (7 mm)
      closed          finger closure >= closed (0.85) -> pre_transport (lift), instead of a contact grip plus
                      settled fingers; closed but off the grasp pose and not holding the box -> pre_close (reopen)
      set down        a box in the hand with its bottom within set_down of the tower top (xy within place_xy[1])
                      -> release, instead of waiting for the support contact
      released        closure <= opened (0.5) instead of fingers back at the open profile"""
    bands, prev = scene.bands, memory.prev
    v3 = bands.switching in ('v3', 'v3.1')
    n = len(state.pose)
    # 1: a box in the hand (lifted, or gripped and not resting on the tower / zone)
    in_hand = [i for i in range(n) if not state.placed[i] and not state.lost[i] and not state.on_support[i]
               and (state.held[i] or state.grip[i])]
    if in_hand:
        b = max(in_hand, key=lambda i: (state.held[i], state.pose[i, 2]))
        p = state.pose[b, :3]
        if v3 and float(np.linalg.norm(p[:2]-state.target_xy)) <= bands.place_xy[1] and \
                state.bounds[b, 0, 2]-state.top_height <= _band(bands.set_down, _in(prev, ('pre_retreat', 'pre_return'), b)):
            return ('pre_return', b, 'released') if released(state, scene, b) else ('pre_retreat', b, 'set_down')
        if not state.held[b] and v3:   # gripped, still resting on the table: lift once the fingers are closed
            if closure(state, scene, b) >= _band(bands.closed, _in(prev, ('pre_transport', 'pre_lower', 'pre_release'), b)):
                return 'pre_transport', b, 'closed'
            # v3.1: the gripped pre_lift target is the live hand (reached by construction), so fingers that stopped
            # closing on the box below `closed` also lift (v3 waited for 0.85 there: a fixed point, MEMO F23)
            if bands.switching == 'v3.1' and memory.fingers_prev is not None and \
                    np.abs(state.fingers-memory.fingers_prev)[scene.finger_flex].max() < bands.finger_settle:
                return 'pre_transport', b, 'settled'
            return 'pre_lift', b, 'grip_closing'
        if not state.held[b]:      # gripped, still resting on the table
            settled = memory.fingers_prev is None or \
                np.abs(state.fingers-memory.fingers_prev)[scene.finger_flex].max() < bands.finger_settle
            if not settled and not _in(prev, ('pre_transport', 'pre_lower', 'pre_release'), b):
                return 'pre_lift', b, 'grip_closing'
            return 'pre_transport', b, 'grip'
        clearance = scene.clearance(b, state.top_height, state.height[b])
        d = float(np.linalg.norm(p[:2]-state.target_xy))
        if d <= _band(bands.place_xy, _in(prev, ('pre_release', 'pre_retreat'), b)) and \
                state.bounds[b, 0, 2] > state.top_height-.005:
            return 'pre_release', b, 'held_over_tower'
        if p[2] >= clearance-_band(bands.carry_z, _in(prev, ('pre_lower', 'pre_release'), b)):
            return 'pre_lower', b, 'held_at_clearance'
        return 'pre_transport', b, 'held_low'
    # 2: a box on the tower top (or zone) with the hand on it
    placing = np.flatnonzero(state.on_support)
    if len(placing):
        b = int(placing[0])
        if (not released(state, scene, b)) if v3 else (state.grip[b] or not fingers_open(state, scene, b)):
            return 'pre_retreat', b, 'placing'
        return 'pre_return', b, 'released'
    # 0: everything placed or lost
    active = next_box(state, scene)
    if active is None:
        top = state.top if state.top is not None else scene.order[-1]
        if state.top is not None and not released(state, scene, top) and \
                state.wrist[2]+scene.offset(top)[2] < state.top_height:
            return 'pre_retreat', top, 'done_opening'
        return 'pre_return', top, 'done'
    # 3: hand on the tower, or low next to it with nothing held
    if state.top is not None:
        top = state.top
        hand = state.wrist+scene.offset(top)
        d_tower = float(np.linalg.norm(hand[:2]-state.target_xy))
        d_box = float(np.linalg.norm(state.wrist[:2]+scene.offset(active)[:2]-state.pose[active, :2]))
        lowest = min(return_height(state, scene, top),
                     scene.clearance(active, state.top_height, state.height[active])-scene.offset(active)[2])
        low = state.wrist[2] < lowest-_band(bands.return_low, _in(prev, ('pre_return', 'pre_retreat')))
        touching = bool((state.touch & state.placed).any())
        if touching or (low and d_tower < bands.near_tower_xy and d_tower < d_box-.01):
            # still around the top box with the fingers opening: finish letting go first
            if not released(state, scene, top) and hand[2] < state.top_height:
                return 'pre_retreat', top, 'opening_at_tower'
            return 'pre_return', top, 'hand_tower' if touching else 'low_near_tower'
    # 4: the next box in order
    b = active
    p = state.pose[b, :3]
    grasp_wrist = p-scene.box_offset(b, 'pre_close', state.height[b])
    hand = state.wrist+scene.offset(b)
    if v3:
        c = closure(state, scene, b)
        closed = c >= _band(bands.closed, _in(prev, ('pre_transport',), b))
        near = np.linalg.norm(hand[:2]-p[:2]) < .03 and abs(hand[2]-p[2]) < .03
        if np.linalg.norm(state.wrist-grasp_wrist) < _band(bands.grasp_pose3, _in(prev, ('pre_lift', 'pre_transport'), b)):
            return ('pre_transport', b, 'closed') if closed else ('pre_lift', b, 'at_grasp_pose')
        if near and closed:                       # closed off the grasp pose, box not in the hand: open, retry
            return 'pre_close', b, 'reopen'
        if near and c > .3:
            return 'pre_lift', b, 'closing'       # fingers closing on the box (it may shift a little)
    else:
        if np.linalg.norm(state.wrist-grasp_wrist) < _band(bands.grasp_pose, _in(prev, ('pre_lift',), b)):
            return 'pre_lift', b, 'at_grasp_pose'
        if state.touch[b] and np.linalg.norm(hand[:2]-p[:2]) < .03 and abs(hand[2]-p[2]) < .03:
            return 'pre_lift', b, 'closing'       # fingers closing on the box (it may shift a little)
    clearance = scene.clearance(b, state.top_height, state.height[b])
    if np.linalg.norm(hand[:2]-p[:2]) < _band(bands.grasp_xy, _in(prev, ('pre_close', 'pre_lift'), b)) and \
            hand[2] <= clearance+.01:
        return 'pre_close', b, 'over_box'
    return 'pre_descend', b, 'approach'


def place_wrist(state, scene, b, box_pos):
    """pp place keyframe wrist: open hand at box b's release pose (box centre box_pos), raised raise_kf."""
    h = state.height[b]
    return box_pos-scene.box_offset(b, 'pre_retreat', h)+np.r_[0., 0., scene.bands.raise_kf]


def pp_decision(state, scene, memory):
    """(type, box, rule) for the pick-and-place designs (Bands.design 'pp4' / 'pp2'), before hysteresis.

    Two modes, from geometry the images show: a box lifted in the hand -> place it on the tower; otherwise
    grasp the next box (next_box). Types reuse the kf8 names and their synthesis, with new targets for two:
      pre_descend    approach: hand above the box at clearance, open                       (pp4 only)
      pre_transport  grasp keyframe: box bottom lift_kf above the table in the closed hand, at its xy
      pre_lower      carry: box above the tower at clearance                                (pp4 only)
      pre_return     place keyframe: box on the tower, hand open and raised raise_kf above its release pose
    Mode switches sit where a keyframe is reached, so a reached keyframe always changes the target: place
    mode is entered once the gripped box is lifted to lift_kf - 5 mm (kept while it stays above 1 cm), and
    left once the box rests on the tower and the open hand is back up near the place keyframe height.
    """
    bands, prev = scene.bands, memory.prev
    four = bands.design == 'pp4'
    n = len(state.pose)
    lift = state.bounds[:, 0, 2]                 # box bottom above the table
    carrying = ('pre_lower', 'pre_return')
    in_hand = [i for i in range(n) if not state.placed[i] and not state.lost[i] and not state.on_support[i]
               and (state.held[i] or state.grip[i])
               and lift[i] >= (.01 if _in(prev, carrying, i) else bands.lift_kf-.005)]
    if in_hand:
        b = max(in_hand, key=lambda i: (state.held[i], state.pose[i, 2]))
        if four and np.linalg.norm(state.pose[b, :2]-state.target_xy) > _band(bands.place_xy,
                                                                              _in(prev, ('pre_return',), b)):
            return 'pre_lower', b, 'carry'
        return 'pre_return', b, 'place'
    placing = np.flatnonzero(state.on_support)
    if len(placing):                             # set down on the tower top, the hand still on it
        return 'pre_return', int(placing[0]), 'placing'
    gripped = [i for i in range(n) if state.grip[i] and not state.placed[i] and not state.lost[i]]
    if gripped:                                  # closed on a box still (nearly) on the table: lift that one
        return 'pre_transport', max(gripped, key=lambda i: lift[i]), 'gripped'
    active = next_box(state, scene)
    if state.top is not None:                    # just released: raise the open hand before moving on
        top = state.top
        kf_z = place_wrist(state, scene, top, state.pose[top, :3])[2]
        low = state.wrist[2] < kf_z-(.005 if _in(prev, ('pre_return',), top) else .02)
        d_tower = float(np.linalg.norm(state.wrist[:2]+scene.offset(top)[:2]-state.target_xy))
        d_box = grasp_distance(state, scene, active) if active is not None else np.inf
        touching = bool((state.touch & state.placed).any())
        if touching or (low and d_tower < bands.near_tower_xy and d_tower < d_box-.01):
            return 'pre_return', top, 'hand_tower' if touching else 'raise'
    if active is None:
        top = state.top if state.top is not None else scene.order[-1]
        return 'pre_return', top, 'done'
    b = active
    if four:
        hand = state.wrist+scene.offset(b)
        clearance = scene.clearance(b, state.top_height, state.height[b])
        near = grasp_distance(state, scene, b) < _band(bands.grasp_xy, _in(prev, ('pre_transport',), b)) and \
            hand[2] <= clearance+.01
        if not near:
            return 'pre_descend', b, 'approach'
    return 'pre_transport', b, 'grasp'


def _next_target(prev, state, scene):
    """The keyframe after prev = (type, box) in the kf8 sequence; after pre_return, the next box's first one."""
    t, b = prev
    if t == 'pre_return':
        b2 = next_box(state, scene, exclude=(b,) if not state.placed[b] else ())
        return None if b2 is None else ('pre_descend', b2)
    return (NEXT[t], b)


def _latent_switch(new, rule, state, scene, memory):
    """v3.1 on top of the state tests (kf8): (emit, rule), or (None, rule) to fall through to the hysteresis.
    d (memory.reach_d) is the latent distance of the target emitted last block (memory.prev).
      reached    d < reach_d, and the state test still asks for that target -> its next keyframe
      converged  no progress for converge_blocks and d < converge_d -> its next keyframe
      watchdog   no progress for watchdog_blocks and d >= converge_d, in a grasp phase -> back off (BACKOFF)
    A latent advance is latched against a state test one stage behind (the test has not caught up); a back-off
    is latched against a state test one stage ahead until the back-off target is reached. Anything else (the
    state test ahead of an advance, two or more stages behind, another box) releases the latch: outcome checks
    stay with the state, e.g. a box that does not rise with the hand goes back to pre_close.
    Not used: pre_lift while gripped (its target is the live hand, d = 0 by construction) and reached for
    pre_release (a 2 cm wrist error is d ~ 0.03; only converged releases there)."""
    bands, prev = scene.bands, memory.prev
    d, memory.reach_d = memory.reach_d, None
    if prev is None or d is None:
        return None, rule
    if prev != memory.d_target:
        memory.d_target, memory.d_hist, memory.no_progress = prev, [], 0
    h = memory.d_hist
    memory.no_progress = 0 if not h or d < min(h)-bands.progress_d else memory.no_progress+1
    h.append(float(d))
    if memory.latch is not None:
        kind, lt = memory.latch
        ds = STAGE[new[0]]-STAGE[lt[0]]
        if kind == 'advance':
            hold = new[1] == lt[1] and ds == -1
        else:
            hold = new[1] == lt[1] and ds == 1 and prev == lt and \
                not (d < bands.reach_d or (memory.no_progress >= bands.converge_blocks and d < bands.converge_d))
        if hold:
            return lt, rule+':latched'
        memory.latch = None
    if new != prev or (prev[0] == 'pre_lift' and state.grip[prev[1]]):
        return None, rule
    reached = d < bands.reach_d and prev[0] != 'pre_release'
    converged = memory.no_progress >= bands.converge_blocks and d < bands.converge_d
    if reached or converged:
        nxt = _next_target(prev, state, scene)
        if nxt is not None:
            memory.latch = ('advance', nxt)
            return nxt, rule+(':reached' if reached else ':converged')
    if memory.no_progress >= bands.watchdog_blocks and d >= bands.converge_d and prev[0] in BACKOFF:
        back = (BACKOFF[prev[0]], prev[1])
        memory.latch = ('backoff', back)
        return back, rule+':backoff'
    return None, rule


def _forward(new, old, design='kf8'):
    if old is None:
        return True
    if new == old:
        return True
    if old[0] == 'pre_return' and new[0] == FIRST[design]:
        return True
    return STAGE[new[0]] > STAGE[old[0]]


def _events(state, decision, memory, scene):
    """Transition events of this block (logging and flags only)."""
    out = []
    old = memory.state_prev
    if old is not None:
        for i in range(len(state.pose)):
            if old.held[i] and not state.held[i] and not state.on_support[i] and not state.placed[i] \
                    and not state.grip[i]:
                out.append(('drop', i))
            if state.lost[i] and not old.lost[i]:
                out.append(('lost', i))
            if state.tipped[i] and not old.tipped[i]:
                out.append(('tipped', i))
            if old.pending[i] and not state.pending[i] and not state.members[i] and not state.touch_now[i]:
                out.append(('misplaced', i))
            if old.placed[i] and not state.placed[i] and not state.touch[i] and not state.held[i] \
                    and not state.on_support[i]:
                out.append(('collapse', i))
        prev = memory.prev
        if prev is not None and prev[1] == decision[1] and prev[0] in ('pre_lift', 'pre_transport') \
                and decision[0] in ('pre_descend', 'pre_close') and not old.held[prev[1]]:
            out.append(('grasp_fail', prev[1]))
        if decision[2] == 'hand_tower' and not (prev is not None and prev[0] == 'pre_return'
                                                 and (old.touch & old.placed).any()):
            out.append(('hand_tower', decision[1]))
    return out


def classify(rows, qpos, scene, memory=None):
    """Current g1/g2 (type, box) from the last privileged rows and qpos. Updates memory (hysteresis and
    event bookkeeping) and returns a Decision."""
    memory = memory if memory is not None else Memory()
    state = predicates(rows, qpos, scene)
    design = scene.bands.design
    t, b, rule = (raw_decision if design == 'kf8' else pp_decision)(state, scene, memory)
    new = (t, b)
    latent = None
    if design == 'kf8' and scene.bands.switching == 'v3.1':
        latent, rule = _latent_switch(new, rule, state, scene, memory)
    if latent is not None:
        emit, memory.back = latent, None
    elif _forward(new, memory.prev, design):
        emit, memory.back = new, None
    else:
        count = memory.back[2]+1 if memory.back is not None and memory.back[:2] == new else 1
        memory.back = (t, b, count)
        if count >= 2:
            emit, memory.back = new, None
        else:
            emit, rule = memory.prev, rule+':held_back'
    events = _events(state, (emit[0], emit[1], rule), memory, scene)
    memory.same_blocks = memory.same_blocks+1 if emit == memory.prev else 0
    if memory.same_blocks == STALL_BLOCKS:
        events.append(('stall', emit[1]))
    for name, i in events:
        memory.events[name] += 1
        if name in FAILURES:
            memory.failed = True
            memory.troubled.add(int(i))
    for i in list(memory.troubled):
        if state.official[i]:
            memory.troubled.discard(i)
    memory.max_count = max(memory.max_count, state.count)
    type1, box1 = emit
    done = rule.startswith('done')
    if type1 == 'pre_return':
        b2 = next_box(state, scene, exclude=(box1,) if not state.placed[box1] else ())
        if b2 is None or done:
            type2, box2, valid2 = type1, box1, False
        else:
            type2, box2, valid2 = FIRST[design], b2, True
    else:
        type2, box2, valid2 = NEXT_BY[design][type1], box1, True
    flags = (POST_FAILURE if memory.failed else 0) | \
        (RECOVERY if (box1 in memory.troubled or state.count < memory.max_count) else 0)
    memory.prev, memory.state_prev, memory.fingers_prev = emit, state, state.fingers.copy()
    decision = Decision(type1, int(box1), type2, int(box2), bool(valid2), rule,
                        [dict(event=name, box=int(i)) for name, i in events], int(flags), t, int(b))
    return decision, state


# ---------------------------------------------------------------- target configurations

@dataclass
class KeyframeSpec:
    """A synthesized keyframe: wrist slide qpos (3,), finger qpos (22,), and boxes moved to (pos, quat)."""
    type: str
    box: int
    wrist: np.ndarray
    fingers: np.ndarray
    moves: tuple = ()

    def key(self):
        r = lambda x, s: tuple(int(v) for v in np.round(np.asarray(x)/s))
        return (self.type, self.box, r(self.wrist, .005), r(self.fingers, .05),
                tuple((b, r(p, .005), r(q, .02)) for b, p, q in self.moves))


def _hand_closed(state, scene, b, kf_type):
    """Fingers and box offset (box - wrist) of a closed hand on box b: live while it is gripped."""
    if state.grip[b]:
        return state.fingers.copy(), state.pose[b, :3]-state.wrist
    return scene.fingers(b, kf_type, state.height[b]), scene.box_offset(b, kf_type, state.height[b])


def _top_after(state, scene, after):
    """Tower top height once g1 (`after`) is reached: a box g1 sets on the tower, or the box being let go."""
    top = state.top_height
    if after is None:
        return top
    if after.type in ('pre_release', 'pre_retreat', 'pre_return'):
        for mb, mp, _ in after.moves:
            top = max(top, float(mp[2])+state.height[mb]/2)
        if state.on_support[after.box]:
            top = max(top, float(state.bounds[after.box, 1, 2]))
    return top


def target_spec(kf_type, b, state, scene, after=None):
    """KeyframeSpec of keyframe (kf_type, box b) from the live state; `after` is the g1 spec when this is g2
    (its moved box and wrist are where g1 leaves them)."""
    pose = state.pose
    quat = pose[b, 3:].copy()
    moved = {m[0]: (np.asarray(m[1]), np.asarray(m[2])) for m in (after.moves if after is not None else ())}
    pos_b = moved[b][0] if b in moved else pose[b, :3]
    top_height = _top_after(state, scene, after)
    h = state.height[b]                # as it lies: a tall box on its side keeps lying on its side
    if scene.bands.design != 'kf8' and kf_type == 'pre_transport':
        # pp grasp keyframe: the box raised to lift_kf (bottom above the table) in the closed hand, same xy
        fingers, off = _hand_closed(state, scene, b, kf_type)
        target = np.r_[pos_b[:2], max(float(pos_b[2]), h/2+scene.bands.lift_kf)]
        return KeyframeSpec(kf_type, b, target-off, fingers, ((b, target, quat),))
    if scene.bands.design != 'kf8' and kf_type == 'pre_return':
        # pp place keyframe: the box resting on the tower top, the hand open and raised above its release pose
        fingers = scene.fingers(b, 'pre_retreat', h)
        if state.placed[b] or state.on_support[b]:
            box_pos, moves = pose[b, :3].copy(), ()
        else:
            box_pos = np.r_[state.target_xy, top_height+h/2]
            moves = ((b, box_pos, rest_quat(quat)),)
        return KeyframeSpec(kf_type, b, place_wrist(state, scene, b, box_pos), fingers, moves)
    if kf_type == 'pre_descend':
        c = scene.clearance(b, top_height, h)
        wrist = np.r_[pos_b[:2], c]-scene.offset(b)
        return KeyframeSpec(kf_type, b, wrist, scene.fingers(b, kf_type, h))
    if kf_type == 'pre_close':
        return KeyframeSpec(kf_type, b, pos_b-scene.box_offset(b, kf_type, h), scene.fingers(b, kf_type, h))
    if kf_type == 'pre_lift':
        fingers, off = _hand_closed(state, scene, b, kf_type)
        return KeyframeSpec(kf_type, b, pos_b-off, fingers)
    if kf_type in ('pre_transport', 'pre_lower', 'pre_release'):
        fingers, off = _hand_closed(state, scene, b, kf_type)
        top = state.top_height
        if kf_type == 'pre_release':
            target = np.r_[state.target_xy, top+h/2]
            quat = rest_quat(quat)
        else:
            xy = pose[b, :2] if kf_type == 'pre_transport' else state.target_xy
            target = np.r_[xy, scene.clearance(b, top, h)]
        return KeyframeSpec(kf_type, b, target-off, fingers, ((b, target, quat),))
    if kf_type == 'pre_retreat':
        fingers = scene.fingers(b, kf_type, h)
        if after is not None:          # after pre_release: box on the tower, wrist where it let go
            return KeyframeSpec(kf_type, b, after.wrist.copy(), fingers, after.moves)
        if state.on_support[b] or state.placed[b]:
            return KeyframeSpec(kf_type, b, state.wrist.copy(), fingers)
        target = np.r_[state.target_xy, state.top_height+h/2]
        return KeyframeSpec(kf_type, b, target-scene.box_offset(b, kf_type, h), fingers, ((b, target, rest_quat(quat)),))
    if kf_type == 'pre_return':
        xy = after.wrist[:2] if after is not None else state.wrist[:2]
        top = top_height
        if state.on_support[b]:
            top = max(top, float(state.bounds[b, 1, 2]))
        z = return_height(state, scene, b, top)
        return KeyframeSpec(kf_type, b, np.r_[xy, z], scene.fingers(b, kf_type, h), after.moves if after else ())
    raise ValueError(kf_type)


def subgoal_specs(decision, state, scene):
    g1 = target_spec(decision.type1, decision.box1, state, scene)
    if not decision.valid2:
        return [g1, g1]
    return [g1, target_spec(decision.type2, decision.box2, state, scene, after=g1)]


def compose(scratch, model, live, spec, scene):
    """scratch <- live with the hand (and moved boxes) set to spec (None: no edit). Kinematics only."""
    import mujoco
    mujoco.mj_copyData(scratch, model, live)
    if spec is not None:
        scratch.qpos[scene.qids[:3]] = spec.wrist
        scratch.qpos[scene.qids[3:]] = spec.fingers
        for b, pos, quat in spec.moves:
            q = scene.object_qids[b]
            scratch.qpos[q:q+3] = pos
            scratch.qpos[q+3:q+7] = quat
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    mujoco.mj_camlight(model, scratch)
    return scratch


def render_tiled(env, data):
    """The agent's (H, 2H, 3) front|side frame of `data`, with the env's own renderer and options."""
    from cube_pick.env import CAMERAS
    if env.renderer is None:
        env.render()
    frames = []
    for camera in CAMERAS:
        env.renderer.update_scene(data, camera=camera, scene_option=env.visual_options)
        frames.append(env.renderer.render().copy())
    return np.concatenate(frames, axis=1)


def _pose_changed(a, b, pos_m=.005, deg=3.):
    if a is None or a.shape != b.shape:
        return True
    if np.abs(a[:, :3]-b[:, :3]).max() > pos_m:
        return True
    dots = np.abs((a[:, 3:]*b[:, 3:]).sum(-1)).clip(0, 1)
    return bool((2*np.degrees(np.arccos(dots)) > deg).any())


class RuleSubgoaler:
    """Online rule labels for one episode, inside the env process (EpisodeEnv).

    update() -> record dict (types, boxes, events, flags); images: (2, H, 2H, 3) uint8 synthesized g1/g2,
    re-rendered only when a spec (type, box, target rounded to 5 mm) or a box the specs do not move
    changed (> 5 mm / 3 deg). fresh is True after a re-render until take_images()."""

    def __init__(self, env, goal=None, half=None, postures=None, render=True, bands=None):
        import mujoco
        if isinstance(postures, str) or hasattr(postures, 'parts'):
            from assignment.training.subgoal.grasp_postures import Postures
            postures = Postures.load(postures)
        self.env, self.render = env, render
        self.scene = Scene.from_env(env, goal, half, postures, bands)
        self.scratch = mujoco.MjData(env.model) if render else None
        self.memory = Memory()
        self.decision = self.state = self.specs = None
        self.keys, self.fixed_poses, self.images, self.fresh = None, None, None, False
        self.renders = 0
        self.type_blocks = Counter()

    def update(self, step=None):
        env = self.env
        decision, state = classify(list(env.history), env.data.qpos, self.scene, self.memory)
        specs = subgoal_specs(decision, state, self.scene)
        self.decision, self.state, self.specs = decision, state, specs
        self.type_blocks[decision.type1] += 1
        if self.render:
            keys = [s.key() for s in specs]
            moved = {m[0] for s in specs for m in s.moves}
            fixed = np.stack([env.data.qpos[q:q+7] for k, q in enumerate(self.scene.object_qids)])
            mask = np.array([k not in moved for k in range(len(fixed))])
            changed = keys != self.keys or self.fixed_poses is None or \
                _pose_changed(self.fixed_poses[mask], fixed[mask])
            if changed:
                self.images = np.stack([self.synthesize(s) for s in specs])
                self.keys, self.fixed_poses, self.fresh = keys, fixed, True
                self.renders += 1
        out = decision.record()
        out['rendered'] = bool(self.render and self.fresh)
        return out

    def progress(self, d):
        """v3.1: latent distance (gap2) of the current frame to the g1 emitted at this block; used at the next
        update (the encoder runs outside the env process, so it arrives one block late, as at deployment)."""
        self.memory.reach_d = None if d is None else float(d)

    def synthesize(self, spec):
        compose(self.scratch, self.env.model, self.env.data, spec, self.scene)
        return render_tiled(self.env, self.scratch)

    def take_images(self):
        """The g1/g2 images if they changed since the last call, else None."""
        if not self.fresh:
            return None
        self.fresh = False
        return self.images

    def scratch_for(self, k=0):
        """Scratch MjData composed to spec k (g1 = 0), for a high-resolution video render."""
        return compose(self.scratch, self.env.model, self.env.data, self.specs[k], self.scene)

    def summary(self):
        return dict(events={k: int(self.memory.events[k]) for k in EVENTS},
                    type_blocks={k: int(self.type_blocks[k]) for k in KEPT}, renders=int(self.renders))
