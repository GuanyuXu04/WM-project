"""Counterfactual trajectory & subgoal dataset collector for RRST and LatentRGBDecoder.

Generates paired (nominal subgoals G^(0), perturbed prefix trajectory z_{0:t}, counterfactual
oracle subgoals G*(s_t)) strictly on non-val splits (default: --split train) so the 300-scene
val benchmark experiences zero data leakage.

Perturbation families per training scene (magnitudes calibrated on closed-loop DF rollouts, event stages on
the e9 test-time failure distribution; see EVENT_STAGE_P, _offset_radius, _drop_distance):
  1. nominal   : Unperturbed scripted trajectory (teaches identity preservation Delta = 0).
  2. offset    : Off-centre placements on a random subset of boxes 1-3 (4-38 mm, 20% near-identity), which
                 sometimes topple (teaches re-centring future carry_end / post_place on the actual tower).
  3. swapped   : Permuted box pick order (teaches object-identity permutation).
  4. slip_drop : One event at tower height k ~ EVENT_STAGE_P: a weak grasp + nudge (slip), a release over the
                 tower edge or on the way (drop, 5-300 mm from the target), or carrying the box below the
                 tower top so it strikes the tower (knock / collapse).
  5. compound  : An offset followed by a later swap / slip / drop / knock, with stronger OU action noise.
  plus closed-loop diffusion-policy (df) rollouts for --onpolicy-frac of the scenes, with anchors preferring
  states right after a real failure (box lost from the hand, tower losing a box).
Anchors are taken after the perturbation and spread over tower heights (_anchor_trial_order), and prefixes
run to the full horizon so every height can be reached.

Counterfactual targets (schema v2): the oracle resumes the controller phase in progress and its frames are
time-warped onto the nominal subgoals between matching controller-phase boundaries, so an oracle branched from an
unperturbed state reproduces G^(0) (identity test: ~0.02 nominal subgoal gaps).

Pipeline (workers write their own outputs, only metadata crosses processes):
  * simulation workers are physics only (no torch, GL disabled): one env per scene, and every rollout's MuJoCo
    states are spooled to <out>/_spool/s{seed}/ as soon as it is simulated; meta.pkl, written last, marks a
    finished simulation;
  * the main process (the only GL and CUDA context) renders the spooled states, encodes them with the frozen
    world model + probes, writes episodes/, decoder/ samples (fsync'ed) and, last, the completion marker
    scenes/s{seed}.json, then deletes the spool;
  * --resume skips completed scenes and reuses finished spooled simulations; the run ends by assembling
    manifest.json + decoder_frames.u8 / decoder_latents.npz (also available any time via --finalize-only).

Usage:
    python -m assignment.training.planning.rrst_data \\
        --out dataset/rrst/train-cf --scenes 400 --workers 12 --gpus 0 --resume
"""
import argparse
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import shutil
import time

# Simulation workers must never open a GL/EGL context: on this kind of laptop the NVIDIA GPU can also drive a
# display, and a dozen processes creating/destroying EGL contexts took the display (and once the GPU's GSP
# firmware) down. The main process sets RRST_SIM_WORKER=1 for the pool; spawned workers import this module
# before anything else, so GL is disabled before mujoco is imported and any accidental render() raises.
if os.environ.get('RRST_SIM_WORKER') == '1':
    os.environ['MUJOCO_GL'] = 'disable'
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MUJOCO_EGL_DEVICE_ID', '0')

import mujoco
import numpy as np

from assignment.training.data.cache import ACTION_DIM, STRIDE
from assignment.training.data.signals import row_lifted, structure, tower
from assignment.training.planning.rrst_layout import NUM_STAGES, decompose_subgoals

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# v2: counterfactual targets phase-aligned to G0 (identity test: unperturbed anchors give G* == G0), oracle
# resumes in-progress phases, frozen-stage subgoals are not labelled. Not resumable from v1 data.
SCHEMA = 'rrst-counterfactual-v2'
# p2: event stage over k=0..3, DF-calibrated magnitudes, knock (collapse) events, anchors after the event spread
# over tower heights, full-horizon prefixes, 300-block on-policy rollouts with failure-triggered anchors.
PERTURBATIONS = 'p2'
DEFAULT_WORLD_MODEL = PROJECT_ROOT / 'checkpoints/stack-baseline/smwm-c3.pt'
DEFAULT_POLICY = PROJECT_ROOT / 'checkpoints/stack-baseline/df-smwm-c1-sigma04.pt'
DEFAULT_HOLDING_PROBE = PROJECT_ROOT / 'checkpoints/probe/holding-mlp-c1.pt'
DEFAULT_CONTACT_PROBE = PROJECT_ROOT / 'checkpoints/probe/contact-mlp-c1.pt'
DEFAULT_COUNT_PROBE = PROJECT_ROOT / 'checkpoints/probe/count5-mlp-c1.pt'


def _init_worker(nice=0):
    """Simulation worker setup. GL is already disabled for this process (see the top of the module)."""
    if nice:
        os.nice(nice)


def _render_tiled(env):
    return np.concatenate(list(env.render()), axis=1)


def _get_mj_state(env):
    buf = np.empty(mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(env.model, env.data, buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    return buf


def _set_mj_state(env, state_buf, targets, elapsed_steps, history_rows):
    mujoco.mj_setState(env.model, env.data, state_buf, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(env.model, env.data)
    env.targets = targets.copy()
    env.elapsed_steps = int(elapsed_steps)
    env.start_time = float(env.data.time) - elapsed_steps * 0.1
    env.status, env.stop_reason = 'running', None
    env.history.clear()
    for r in history_rows[-31:]:
        env.history.append(r)
    if not env.history:
        env.history.append(env.privileged())


def _is_upright(env, obj_idx):
    body_id = env.object_ids[obj_idx]
    rmat = env.data.xmat[body_id].reshape(3, 3)
    return abs(float(rmat[2, 2])) > 0.80


def _scene_env(seed):
    """One StackTaskEnv per scene, reused by every rollout of that scene in a worker (reset is deterministic:
    mj_resetData + fixed settling, no RNG), instead of building and compiling a new model for each rollout."""
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    return StackTaskEnv(TaskConfig(target_count=NUM_STAGES, horizon=1795, terminate_on_ground=False), seed)


def _restart(te, seed, horizon):
    """Put the scene env back at the scene's initial state for a new rollout (identical to a fresh env)."""
    from assignment.training.data.task import TaskConfig
    te.task = TaskConfig(target_count=NUM_STAGES, horizon=horizon, terminate_on_ground=False)
    te.reset(('init', seed))
    return te.env


def _fast_step(te, action):
    """StackTaskEnv.step without the RL reward, shaping levels and observation features, which this collector
    never reads. Same physics and the same members / hold / success / truncation bookkeeping, so the same
    (terminated, truncated, info['count'], info['placed'])."""
    task, env = te.task, te.env
    env.step(action)
    te.steps += 1
    row = env.history[-1]
    te.members, te.phi = structure(row, te.goal, te.half)
    ground = row['object_ground_contacts'] > 0
    new_ground = int((ground & ~te.ground).sum())
    te.ground = ground
    count = int(tower(row, te.goal, te.half)[0].sum())
    released = row['object_hand_contacts'].sum() == 0
    te.hold = te.hold + 1 if count >= te.start_count + task.target_count and released else 0
    terminated = te.hold >= task.success_hold_steps or (task.terminate_on_ground and new_ground > 0)
    truncated = not terminated and (te.steps >= task.horizon or env.status != 'running')
    return terminated, truncated, dict(count=count, placed=count - te.start_count)


def _is_held(te):
    return bool((row_lifted(te.env.history[-1]) & ~te.members).any())


def _block_actions(raw_actions, n_frames):
    """(n_frames, ACTION_DIM) STRIDE-step action blocks aligned with frames taken every STRIDE steps."""
    n_blocks = n_frames - 1
    out = np.zeros((n_frames, ACTION_DIM), dtype=np.float32)
    if n_blocks > 0:
        acts = np.zeros((n_blocks * STRIDE, ACTION_DIM // STRIDE), np.float32)
        k = min(len(raw_actions), n_blocks * STRIDE)
        acts[:k] = np.asarray(raw_actions[:k], np.float32)
        out[:n_blocks] = acts.reshape(n_blocks, ACTION_DIM)
    return out


def _finger_closure(pol, env):
    """Fraction (0 open .. 1 closed) of the current finger targets between the box's open/closed calibration."""
    span = pol.closed - pol.open
    use = np.abs(span) > 1e-3
    if not use.any():
        return 0.0
    return float(np.clip(np.median((env.targets[3:][use] - pol.open[use]) / span[use]), 0.0, 1.0))


def make_counterfactual_oracle(task_env, seed):
    """Build a privileged recovery controller from the live MuJoCo state that continues whatever is in progress.

    The tower (hands-free, table-rooted members) gives the completed stages. The box the hand is working on
    becomes the current stage and the controller resumes in the phase the state shows, so that from an
    unperturbed state it replays the nominal controller (identity test: G* == G0):
      - a lifted box: lift / transport / lower, by height and distance to the tower top;
      - a box resting on the tower top (or on the goal zone, first box) under the hand: release, with the
        finger opening inferred from the current finger targets;
      - a box resting on the table under the hand: descend / close, with the finger closure inferred;
      - free hand right above the next box and below the approach height: descend;
      - otherwise the controller's own select -> clear -> approach.
    Also handles out-of-order towers (remaining boxes reordered around what is stacked / in hand) and
    displaced or tipped boxes (upright boxes first; live box height for tipped boxes)."""
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.signals import in_goal_zone

    env = task_env.env
    row = env.history[-1]
    members, _ = tower(row, task_env.goal, task_env.half)
    # In hand: touched and resting on nothing. Unlike row_lifted() no minimum height, so a box being lowered
    # the last few millimetres onto the table counts as held, not as a loose box to pick up again.
    resting = (row['object_table_contacts'] > 0) | (row['object_contacts'].sum(-1) > 0)
    up = (row['object_hand_contacts'] > 0) & ~resting & ~members
    touched = (row['object_hand_contacts'] > 0) & ~members & ~up

    pol = ScriptedStackPolicy(env, 'nominal', seed, recovery=True, max_retries=6, max_object_retries=3)
    stable = sorted(np.flatnonzero(members).tolist(), key=lambda i: float(row['object_bounds'][i, 1, 2]))
    top = stable[-1] if stable else None
    held_idxs = np.flatnonzero(up).tolist()
    held = held_idxs[0] if held_idxs else None

    placing = grasping = None
    for i in np.flatnonzero(touched).tolist():
        on_top = (top is not None and (row['object_contacts'][i, top] > 0 or row['object_support'][top, i] > 0))
        on_goal = (top is None and row['object_table_contacts'][i] > 0
                   and bool(in_goal_zone(row['object_bounds'][i], task_env.goal, task_env.half)))
        if (on_top or on_goal) and placing is None:
            placing = i
        elif row['object_table_contacts'][i] > 0 and grasping is None:
            grasping = i
    current = held if held is not None else placing if placing is not None else grasping

    # Remaining loose on-table boxes: the one in hand first, then upright first, then nominal height/mass rank.
    rank_map = {obj_i: r for r, obj_i in enumerate(pol.order)}
    remaining = sorted(
        (i for i in range(len(pol.order))
         if i not in stable and i != current and row['object_ground_contacts'][i] == 0),
        key=lambda i: (0 if _is_upright(env, i) else 1, rank_map[i]),
    )
    new_order = stable + ([current] if current is not None else []) + remaining
    if len(new_order) < NUM_STAGES:
        return None, len(stable), (held is not None)

    pol.order = [int(i) for i in new_order]
    pol.profiles.order = pol.order.copy()
    pol.profiles.active_cycle = -1
    pol.cursor = len(stable)
    pol.done = False
    if pol.cursor >= NUM_STAGES:
        pol.done = True
        return pol, len(stable), False

    pol.select(env)
    pol.previous_scored = set(stable)

    i_cur = pol.index
    spec_dz = float(env.config.objects[i_cur].size[2])
    live_dz = float(row['object_bounds'][i_cur, 1, 2] - row['object_bounds'][i_cur, 0, 2])
    # A tipped box on the table gets its live height; held/upright boxes keep the nominal one (as select() does).
    box_dz = spec_dz if (i_cur == held or _is_upright(env, i_cur)) else live_dz
    pol.source = row['object_pose'][i_cur, :3].copy()
    pol.lift_start = float(pol.source[2])
    if stable:
        pol.support = top
        pol.goal = row['object_pose'][top, :2].copy()
        pol.support_height = float(row['object_bounds'][top, 1, 2])
    else:
        pol.support = None
        pol.goal = np.array([env.config.goal_x, env.config.goal_y])
        pol.support_height = 0.0
    pol.clearance = max(0.18, pol.support_height + box_dz + 0.06)

    wrist = env.data.qpos[env.qids[:3]].copy()
    offset = env.rotation @ pol.center
    pos = row['object_pose'][i_cur, :3]
    phase, age = 'clear', 0
    if i_cur == held:
        if np.linalg.norm(pos[:2] - pol.goal) < 0.006 and pos[2] < pol.clearance - 0.004:
            phase = 'lower'
        else:
            phase = 'transport' if pos[2] >= pol.clearance - 0.012 else 'lift'
    elif i_cur == placing:
        pol.release_wrist = wrist
        phase, age = 'release', int(round(25 * (1.0 - _finger_closure(pol, env))))
    else:
        # Descent runs at the 4 mm/step z limit; its age matters (it can end on the age >= 40 timeout).
        descend_age = int(max(0.0, pol.clearance - offset[2] - wrist[2]) / 0.004)
        if i_cur == grasping:
            c = _finger_closure(pol, env)
            phase, age = ('close', min(25, int(round(15 * c)))) if c > 0.05 else ('descend', descend_age)
        elif (np.linalg.norm(wrist[:2] - (pol.source[:2] - offset[:2])) < 0.006
              and wrist[2] < pol.clearance - offset[2] - 0.003):
            phase, age = 'descend', descend_age
    pol.phase, pol.age = phase, age
    return pol, len(stable), (held is not None)


def _phase_of(label):
    return label.rsplit('/', 1)[-1] if label else 'stop'


def _phase_timeline(stages, phases):
    """Per-stage controller-phase intervals of the last attempt at each stage.

    stages[t-1], phases[t-1]: policy cursor and controller phase while computing control step t, whose
    resulting state (and frame) has index t. Returns {stage: [[phase, a, b], ...]}: states a..b-1 belong
    to that phase. A 'clear' after other phases of the same stage is a retry, so only the last attempt
    (the one that completed the stage) is kept."""
    tl = {}
    for t, (s, ph) in enumerate(zip(stages, phases), start=1):
        segs = tl.setdefault(int(s), [])
        if segs and segs[-1][0] == ph:
            segs[-1][2] = t + 1
            continue
        if ph == 'clear' and segs:
            segs.clear()
        segs.append([ph, t, t + 1])
    return tl


def _locate(tl, s, t):
    """(phase, u) of state t inside stage s of a timeline, u in [0, 1); (None, 0) if not in its last attempt."""
    for ph, a, b in tl.get(s, []):
        if a <= t < b:
            return ph, (t - a) / (b - a)
    return None, 0.0


def run_nominal_reference(te, seed, every=80, horizon=1795):
    """Nominal scripted rollout (matching goals.py): subgoals every `every` steps until the 4th box is counted.

    Returns MuJoCo states (rendered later by the main process) for the initial frame, the subgoals and the
    STRIDE-step prefix, plus the controller's stage/phase timeline that aligns oracle rollouts to the
    nominal subgoals by phase (see _warp_slots)."""
    from assignment.training.data.scripted import ScriptedStackPolicy

    env = _restart(te, seed, horizon)
    pol = ScriptedStackPolicy(env, 'nominal', seed, recovery=True)
    init_state = _get_mj_state(env)
    stride_states = [init_state]
    sub_states, sub_steps, sub_holds = [], [], []
    raw_actions, stages, phases = [], [], []
    done = False

    for step in range(horizon):
        cursor = pol.cursor
        action, label = pol.action(env, env.elapsed_steps)
        if action is None:
            break
        stages.append(cursor)
        phases.append(_phase_of(label))
        terminated, truncated, info = _fast_step(te, action)
        raw_actions.append(action.copy())
        is_hold = _is_held(te)
        if (step + 1) % STRIDE == 0:
            stride_states.append(_get_mj_state(env))
        done = info['placed'] >= NUM_STAGES
        if done or (step + 1) % every == 0:   # the last subgoal is the moment the 4th box is counted
            sub_states.append(_get_mj_state(env))
            sub_steps.append(step + 1)
            sub_holds.append(is_hold)
        if done or terminated or truncated:
            break

    if not done or len(sub_states) < 8:
        return None
    layout = decompose_subgoals(sub_holds)
    timeline = _phase_timeline(stages, phases)
    slot_phase = []
    for t in sub_steps:
        s = int(stages[t - 1])
        ph, u = _locate(timeline, s, t)
        slot_phase.append((s, ph, u))
    return dict(
        seed=seed,
        init_state=init_state,
        sub_states=np.stack(sub_states),
        sub_steps=np.asarray(sub_steps, np.int32),
        layout=layout,
        stride_states=np.stack(stride_states),
        block_actions=_block_actions(raw_actions, len(stride_states)),
        # Small, picklable alignment reference for every oracle branch of this scene.
        ref=dict(layout=layout, timeline=timeline, slot_phase=slot_phase,
                 sub_steps=[int(t) for t in sub_steps]),
    )


def _warp_slots(ref, orc_tl, k_start, orc_count4):
    """Map each nominal subgoal still ahead of the oracle's start to an oracle state index.

    Nominal subgoal j is the frame at state t_j, inside controller phase ph_j of stage s_j at fraction u_j.
    It maps to the same fraction of the same phase of the same stage in the oracle rollout (piecewise-linear
    time warping between matching phase boundaries); the last subgoal (the 4th box counted) maps to the
    moment the oracle's 4th box is counted. When the oracle replays the nominal controller this is exactly
    a time shift, so an unperturbed anchor gets G* == G0.

    In the stage the oracle starts in, nominal phases before its first phase are behind the anchor; for that
    first phase (and following ones while the oracle spends less time in them than nominal did) the
    fraction already behind is estimated from the remaining duration, u_a = 1 - dur_oracle / dur_nominal.
    Returns {j: oracle state index} (empty if nothing is ahead) or None if a stage is missing."""
    slot_phase, nom_tl = ref['slot_phase'], ref['timeline']
    m_len = len(slot_phase)
    chosen = {}
    for s in range(k_start, NUM_STAGES):
        if not orc_tl.get(s) or not nom_tl.get(s):
            return None
        o = {g[0]: g for g in orc_tl[s]}
        n_segs = nom_tl[s]
        behind = {}
        if s == k_start:
            n_order = [g[0] for g in n_segs]
            first = orc_tl[s][0][0]
            i_first = n_order.index(first) if first in n_order else 0
            catching_up = first in n_order
            for i, (ph, a, b) in enumerate(n_segs):
                if i < i_first:
                    behind[ph] = 1.0
                elif catching_up and ph in o:
                    u_a = min(max(1.0 - (o[ph][2] - o[ph][1]) / (b - a), 0.0), 1.0)
                    behind[ph] = u_a
                    catching_up = u_a > 0.0
        # Stage-level fallback for subgoals in phases the oracle's last attempt does not have.
        a_n, b_n = n_segs[0][1], n_segs[-1][2]
        a_o, b_o = orc_tl[s][0][1], orc_tl[s][-1][2]
        u_stage = min(max(1.0 - (b_o - a_o) / (b_n - a_n), 0.0), 1.0) if s == k_start else 0.0
        for j, (s_j, ph, u) in enumerate(slot_phase):
            if s_j != s:
                continue
            if j == m_len - 1 and orc_count4 is not None:
                chosen[j] = int(orc_count4)
                continue
            if ph is not None and ph in o:
                u_a = behind.get(ph, 0.0)
                if u < u_a or u_a >= 1.0:
                    continue
                _, a2, b2 = o[ph]
                t = a2 + (u - u_a) / (1.0 - u_a) * (b2 - a2)
                chosen[j] = int(np.clip(round(t), a2, b2 - 1))
            else:
                t_j = ref['sub_steps'][j]
                u_s = (t_j - a_n) / max(1, b_n - a_n)
                if u_s < u_stage:
                    continue
                t = a_o + (u_s - u_stage) / max(1e-6, 1.0 - u_stage) * (b_o - a_o)
                chosen[j] = int(np.clip(round(t), a_o, b_o - 1))
    return chosen


def render_states(env, states):
    """Render MuJoCo states (main process only): setState + mj_forward + both cameras. Matches rendering live
    after env.step to ~0.002 nominal subgoal gaps in world-model latent space."""
    frames = []
    for st in np.atleast_2d(states):
        mujoco.mj_setState(env.model, env.data, st, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(env.model, env.data)
        frames.append(_render_tiled(env))
    return np.stack(frames)


def run_oracle_from_snapshot(te, seed, snap, ref, max_oracle_steps=1550):
    """Restore snapshot `snap` into the scene env, run the counterfactual oracle until the 4th box is counted,
    and return the oracle states phase-aligned to the nominal subgoals still ahead (see _warp_slots)."""
    from assignment.training.data.task import TaskConfig

    te.task = TaskConfig(target_count=NUM_STAGES, horizon=1795, terminate_on_ground=False)
    env = te.env
    _set_mj_state(env, snap['mj_state'], snap['targets'], 0, snap['history'])
    row0 = env.history[-1]
    te.members, te.phi = structure(row0, te.goal, te.half)
    te.ground = row0['object_ground_contacts'] > 0
    te.steps = te.hold = te.start_count = 0

    oracle, k_start, held_start = make_counterfactual_oracle(te, seed)
    if oracle is None or k_start >= NUM_STAGES:
        return None

    states = [_get_mj_state(env)]
    stages, phases = [], []
    count4 = None
    for step_i in range(1, max_oracle_steps + 1):
        cursor = oracle.cursor
        action, label = oracle.action(env, env.elapsed_steps)
        if action is None:      # the oracle gave up (or ran out of boxes) before 4 were counted
            break
        stages.append(cursor)
        phases.append(_phase_of(label))
        term, trunc, info = _fast_step(te, action)
        states.append(_get_mj_state(env))
        if info['count'] >= NUM_STAGES and not _is_held(te):
            count4 = step_i     # same event that ends the nominal reference (its last subgoal)
            break
        # A box on the floor can never be a tower member again (and is never picked up): 4 is out of reach,
        # so stop instead of simulating the rest of a branch that is discarded anyway.
        if term or trunc or (env.history[-1]['object_ground_contacts'] > 0).any():
            break
    if count4 is None:
        return None

    chosen = _warp_slots(ref, _phase_timeline(stages, phases), k_start, count4)
    # Training freezes subgoals of completed stages at G0 (stage_id < k_start); a target there could never be met.
    chosen = {j: i for j, i in (chosen or {}).items() if ref['layout'].stage_id[j] >= k_start}
    if not chosen:
        return None
    target_mask = np.zeros(len(ref['slot_phase']), dtype=bool)
    target_mask[list(chosen)] = True
    return dict(
        k_start=k_start,
        held_start=held_start,
        m_star=int(min(chosen)),
        target_mask=target_mask,
        states_by_j={j: states[i] for j, i in chosen.items()},
        oracle_steps=int(len(states) - 1),
    )


# Where perturbations happen (tower height k when the event starts). Test-time failures concentrate at k=1-2
# (e9 goal-fwd, 900 episodes: grasp failures 19/37/36/30% of attempts and drops 12/33/58/35% of lifts at k=0/1/2/3).
EVENT_STAGE_P = np.array([0.2, 0.3, 0.3, 0.2])


def _offset_radius(rng):
    """Placement offset radius (m). Closed-loop DF rollouts place the first box p50 15 / p90 30 mm from the goal
    centre and boxes on a 1-box tower p50 34 / p90 49 mm off its centre; above ~38 mm on 50-60 mm boxes the box
    mostly topples, which the knock event covers. 20% stay small (near-identity) so the model learns when not to
    move the plan."""
    u = rng.random()
    lo, hi = (0.004, 0.012) if u < 0.2 else (0.012, 0.028) if u < 0.7 else (0.028, 0.038)
    ang = float(rng.uniform(0, 2 * np.pi))
    return float(rng.uniform(lo, hi)) * np.array([np.cos(ang), np.sin(ang)])


def _drop_distance(rng):
    """Release the carried box once it is this close (m) to its placement target. DF drops land p25 45 / p50 185 /
    p90 360 mm from the tower: 35% at or over the tower edge, 65% lost on the way."""
    return float(rng.uniform(0.005, 0.04) if rng.random() < 0.35 else rng.uniform(0.04, 0.30))


def _sample_events(mode, rng):
    """Perturbation events of one rollout as {kind: params}; each has the 'stage' (policy cursor) it starts at."""
    def stage(lo=0, hi=3):
        p = EVENT_STAGE_P[lo:hi + 1]
        return int(lo + rng.choice(len(p), p=p / p.sum()))

    def single(kind, s):
        if kind == 'slip':
            ang = float(rng.uniform(0, 2 * np.pi))
            return dict(stage=s, grip=float(rng.uniform(0.32, 0.52)),
                        nudge=float(rng.uniform(0.012, 0.026)) * np.array([np.cos(ang), np.sin(ang)]))
        if kind == 'drop':
            return dict(stage=s, dist=_drop_distance(rng))
        if kind == 'knock':   # carry the box below the tower top so it strikes the tower (collapse)
            return dict(stage=s, depth=float(rng.uniform(0.015, 0.04)))
        raise ValueError(kind)

    if mode == 'offset':
        stages = [s for s in range(3) if rng.random() < 0.5] or [int(rng.integers(3))]
        return {'offset': dict(stage=min(stages), xy={s: _offset_radius(rng) for s in stages})}
    if mode == 'swapped':
        i_a = int(rng.choice([0, 1, 2]))
        i_b = int(rng.choice([j for j in range(4) if j != i_a]))
        return {'swap': dict(stage=min(i_a, i_b), pair=(i_a, i_b))}
    if mode == 'slip_drop':
        s = stage()
        kinds, p = (['slip', 'drop', 'knock'], [0.35, 0.45, 0.20]) if s >= 1 else (['slip', 'drop'], [0.45, 0.55])
        kind = str(rng.choice(kinds, p=p))
        return {kind: single(kind, s)}
    if mode == 'compound':
        s1 = int(rng.integers(2))
        ev = {'offset': dict(stage=s1, xy={s1: _offset_radius(rng)})}
        s2 = stage(s1 + 1, 3)
        kinds = ['slip', 'drop', 'knock'] + (['swap'] if s2 < 3 else [])
        kind = str(rng.choice(kinds))
        if kind == 'swap':
            ev['swap'] = dict(stage=s2, pair=(s2, int(rng.integers(s2 + 1, 4))))
        else:
            ev[kind] = single(kind, s2)
        return ev
    raise ValueError(mode)


def _anchor_trial_order(cands, rng, max_trials, min_gap=4):
    """Order in which to try oracle branches from candidate anchors (b_idx, tag, snap, k, held, priority).

    Round-robin over tower heights k (a random order of the heights present, every round), a random candidate
    of that height in each turn, at least `min_gap` blocks from the ones already picked. Priority candidates
    (after the perturbation / after a real failure) are used if there are any. Replaces trying candidates in
    time order, which put almost every anchor at k <= 1."""
    pool = [c for c in cands if c[5]] or list(cands)
    by_k = {}
    for c in pool:
        by_k.setdefault(c[3], []).append(c)
    order, picked = [], []
    while len(order) < max_trials and any(by_k.values()):
        for k in rng.permutation(sorted(by_k)).tolist():
            group = [c for c in by_k[k] if all(abs(c[0] - b) >= min_gap for b in picked)]
            by_k[k] = group
            if not group or len(order) >= max_trials:
                continue
            c = group[int(rng.integers(len(group)))]
            by_k[k].remove(c)
            order.append(c)
            picked.append(c[0])
    return order


def run_perturbed_prefix_and_anchors(te, seed, mode, rng_seed, ref, anchors_per_rollout=3, horizon=1795):
    """Run a perturbed prefix rollout of `mode` in the scene env and branch the counterfactual oracle from
    anchors after the perturbation, spread over tower heights. Returns MuJoCo states (prefix every STRIDE steps,
    oracle subgoal states), no frames."""
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.signals import ActionNoise, NoiseSpec

    rng = np.random.default_rng([seed, rng_seed, 90210])
    env = _restart(te, seed, horizon)
    pol = ScriptedStackPolicy(env, 'nominal', seed, recovery=True)
    events = _sample_events(mode, rng)
    noise = ActionNoise(NoiseSpec('ou', 0.075 if mode == 'compound' else 0.04, 0.85), rng.integers(1 << 30))
    if 'swap' in events:
        i_a, i_b = events['swap']['pair']
        perm = pol.order.copy()
        perm[i_a], perm[i_b] = perm[i_b], perm[i_a]
        pol.order = perm
        pol.profiles.order = perm.copy()
    offset_map = events['offset']['xy'] if 'offset' in events else {}
    fired = set()

    stride_states = [_get_mj_state(env)]
    raw_actions = []
    cands = []  # (block_idx, tag, snap, k, held, after_event)
    for step in range(horizon):
        if pol.phase == 'select':
            pol.select(env)
            if pol.done:
                break
            c = pol.cursor
            if c in offset_map:
                pol.goal = pol.goal + offset_map[c]
            if 'slip' in events and c == events['slip']['stage'] and 'slip' not in fired:
                ev = events['slip']
                pol.closed = pol.open + ev['grip'] * (pol.closed - pol.open)
                pol.source[:2] = pol.source[:2] + ev['nudge']
                fired.add('slip')
            if 'swap' in events and c == events['swap']['stage']:
                fired.add('swap')

        if ('knock' in events and pol.cursor == events['knock']['stage'] and 'knock' not in fired
                and pol.phase == 'lift'):
            # Carry (only the carry) below the tower top, so the box strikes the tower on its way.
            pol.clearance = pol.support_height - events['knock']['depth']
            fired.add('knock')
        if ('drop' in events and pol.cursor == events['drop']['stage'] and 'drop' not in fired
                and pol.phase == 'transport'):
            pos_xy = env.privileged()['object_pose'][pol.index, :2]
            if np.linalg.norm(pos_xy - pol.goal) < events['drop']['dist']:
                pol.release_wrist = env.data.qpos[env.qids[:3]].copy()
                pol.transition(env, 'release', reason='synthetic_drop')
                fired.add('drop')

        action, label = pol.action(env, env.elapsed_steps)
        if action is None:
            break
        # Maintain offset during lower phase as in VariedBoxController
        phase_name = _phase_of(label)
        if pol.cursor in offset_map and phase_name == 'lower':
            tr = env.privileged()
            pos_xy = tr['object_pose'][pol.index, :2]
            base_goal = (tr['object_pose'][pol.support, :2] if pol.support is not None
                         else np.array([env.config.goal_x, env.config.goal_y]))
            wrist_xy = env.data.qpos[env.qids[:2]]
            desired_xy = wrist_xy + 0.6 * (base_goal + offset_map[pol.cursor] - pos_xy)
            action = action.copy()
            action[:2] = np.clip(desired_xy - env.targets[:2], -0.0015, 0.0015) / env.action_scale[:2]
            action = np.clip(action, -1, 1).astype(np.float32)
        if pol.cursor in offset_map and phase_name in ('release', 'retreat', 'settle'):
            fired.add('offset')   # an off-centre box has been let go (it may stay, or topple: both count)

        noisy_action, _ = noise(action)
        term, trunc, info = _fast_step(te, noisy_action)
        raw_actions.append(noisy_action.copy())

        if (step + 1) % STRIDE == 0:
            b_idx = (step + 1) // STRIDE
            stride_states.append(_get_mj_state(env))
            row = env.history[-1]
            members, _ = tower(row, te.goal, te.half)
            k_now = int(members.sum())
            held = bool((row_lifted(row) & ~members).any())
            if b_idx >= 3 and k_now < NUM_STAGES and not (row['object_ground_contacts'] > 0).any():
                after = bool(fired)
                tag = ('+'.join(sorted(fired)) if after else 'pre_event') + ('_held' if held else '_free')
                cands.append((b_idx, tag, dict(mj_state=_get_mj_state(env), targets=env.targets.copy(),
                                               history=list(env.history)), k_now, held, after))

        if info['placed'] >= NUM_STAGES or term or trunc:
            break

    if not cands or len(stride_states) < 5:
        return None
    solved_anchors = []
    for b_idx, tag, snap, _, _, _ in _anchor_trial_order(cands, rng, 2 * anchors_per_rollout):
        res = run_oracle_from_snapshot(te, seed, snap, ref)
        if res is not None:
            res['block_idx'] = int(b_idx)
            res['tag'] = f'{mode}:{tag}'
            solved_anchors.append(res)
            if len(solved_anchors) >= anchors_per_rollout:
                break
    if not solved_anchors:
        return None

    max_b = max(a['block_idx'] for a in solved_anchors)
    stride_states = stride_states[:max_b + 1]
    return dict(
        mode=mode,
        events={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else
                         {s: x.tolist() for s, x in vv.items()} if isinstance(vv, dict) else vv)
                    for kk, vv in v.items()} for k, v in events.items()},
        fired=sorted(fired),
        stride_states=np.stack(stride_states),
        block_actions=_block_actions(raw_actions, len(stride_states)),
        anchors=solved_anchors,
    )


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save_npz(path, compressed=False, **arrays):
    """Atomic, durable npz write: tmp file, fsync, rename. A scene's completion marker is written only after
    its files, so after a crash or a hard power-off a marker never points at a truncated file."""
    tmp = path.with_name(path.name[:-len('.npz')] + '.tmp.npz')
    with open(tmp, 'wb') as f:
        (np.savez_compressed if compressed else np.savez)(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _spool_rollout(path, roll):
    """Write one rollout's MuJoCo states (prefix + counterfactual subgoal states) to disk; return its metadata."""
    arrays = dict(stride_states=roll['stride_states'], block_actions=roll['block_actions'])
    anchors = []
    for a_i, anc in enumerate(roll['anchors']):
        states_by_j = anc.get('states_by_j')
        if states_by_j is not None:
            js = sorted(states_by_j)
            arrays[f'a{a_i}_js'] = np.asarray(js, np.int32)
            arrays[f'a{a_i}_states'] = np.stack([states_by_j[j] for j in js])
        anchors.append({k: v for k, v in anc.items() if k != 'states_by_j'} | dict(has_states=states_by_j is not None))
    _save_npz(path, **arrays)
    return dict(mode=roll['mode'], file=path.name, anchors=anchors, events=roll.get('events', {}),
                fired=roll.get('fired', []))


def load_spooled_rollout(spool_dir, meta, render):
    """Load a spooled rollout and render its states (`render(states) -> (N, H, W, 3) uint8`)."""
    with np.load(Path(spool_dir) / meta['file']) as f:
        roll = dict(mode=meta['mode'], stride_frames=render(f['stride_states']), block_actions=f['block_actions'],
                    events=meta.get('events', {}), fired=meta.get('fired', []))
        anchors = []
        for a_i, am in enumerate(meta['anchors']):
            anc = {k: v for k, v in am.items() if k != 'has_states'}
            anc['frames_by_j'] = (dict(zip(f[f'a{a_i}_js'].tolist(), render(f[f'a{a_i}_states'])))
                                  if am['has_states'] else None)
            anchors.append(anc)
    roll['anchors'] = anchors
    return roll


def collect_scene_worker(job):
    """Worker entry point: nominal reference + perturbed counterfactual rollouts for one scene.

    Physics only: the worker never renders (GL is disabled in worker processes). Every rollout's MuJoCo
    states are spooled to `spool_root/s{seed}/` as soon as it is simulated; `meta.pkl`, written last, marks
    the spool complete, so a finished simulation survives a crash of the main process and --resume encodes it
    instead of simulating it again. The main process renders, encodes, writes the scene and deletes the spool."""
    i_cand, seed, every, modes, anchors_per_rollout, spool_root = job
    spool = Path(spool_root) / f's{seed:06d}'
    if spool.exists():
        shutil.rmtree(spool)
    spool.mkdir(parents=True)
    te = _scene_env(seed)
    try:
        nom = run_nominal_reference(te, seed, every=every)
        if nom is None:
            shutil.rmtree(spool, ignore_errors=True)
            return dict(seed=seed, i_cand=i_cand, ok=False)

        # 1. Nominal rollout itself (identity supervision across dense anchors)
        n_nom_T = len(nom['stride_states'])
        nom_anchor_bs = np.linspace(2, max(2, n_nom_T - 2), min(4, max(1, n_nom_T - 2)), dtype=int).tolist()
        nom_anchors = []
        for b_idx in sorted(set(nom_anchor_bs)):
            step_now = b_idx * STRIDE
            # Active nominal subgoal index at step_now
            m_star = int(np.searchsorted(nom['sub_steps'], step_now, side='right'))
            m_star = min(m_star, len(nom['sub_steps']) - 1)
            mask = np.arange(len(nom['sub_steps'])) >= m_star
            k_now = int(nom['layout'].stage_id[m_star])
            nom_anchors.append(dict(
                block_idx=int(b_idx),
                tag='nominal',
                k_start=k_now,
                held_start=bool(nom['layout'].hold_mask[m_star]),
                m_star=m_star,
                target_mask=mask,
                states_by_j=None,  # targets are G0 itself
            ))
        _save_npz(spool / 'nom.npz', init_state=nom['init_state'], sub_states=nom['sub_states'])
        metas = [_spool_rollout(spool / 'r00.npz', dict(
            mode='nominal', stride_states=nom['stride_states'], block_actions=nom['block_actions'], anchors=nom_anchors))]
        layout, ref = nom['layout'], nom['ref']
        del nom

        # 2. Perturbed counterfactual rollouts (episode index r = position among the successful rollouts)
        for r_i, mode in enumerate(modes):
            pert = run_perturbed_prefix_and_anchors(
                te, seed, mode, rng_seed=r_i + 1, ref=ref, anchors_per_rollout=anchors_per_rollout)
            if pert is not None:
                metas.append(_spool_rollout(spool / f'r{len(metas):02d}.npz', pert))
            del pert
    finally:
        te.close()

    res = dict(seed=seed, i_cand=i_cand, ok=True, spool=str(spool), layout=layout, ref=ref, rollouts=metas)
    tmp = spool / 'meta.tmp.pkl'
    with open(tmp, 'wb') as f:
        pickle.dump(res, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, spool / 'meta.pkl')
    _fsync_dir(spool)
    return res


def solve_onpolicy_snaps_worker(args_tuple):
    """Worker helper: counterfactual oracle states from candidate on-policy snapshots (physics only)."""
    seed, cand_snaps, ref, anchors_per_rollout = args_tuple
    rng = np.random.default_rng([seed, 4242])
    solved = []
    te = _scene_env(seed)
    try:
        _restart(te, seed, 1795)
        for b_idx, tag, snap, _, _, _ in _anchor_trial_order(cand_snaps, rng, 2 * anchors_per_rollout):
            res = run_oracle_from_snapshot(te, seed, snap, ref)
            if res is not None:
                res['block_idx'] = int(b_idx)
                res['tag'] = tag
                solved.append(res)
                if len(solved) >= anchors_per_rollout:
                    break
    finally:
        te.close()
    return seed, solved


def rollout_onpolicy_prefix(agent, te, seed, resolution, max_blocks=300, every=3):
    """Closed-loop Diffusion-Forcing policy rollout of one scene (main process: GPU policy, CPU physics).

    Renders live (the policy needs the frames). Candidate anchors every `every` blocks, flagged as priority
    for a while after a real failure (a box falling out of the hand, the tower losing a box): those are the
    states RRST has to handle at test time. 300 blocks reach towers of 2-3 boxes (120 never left k = 0-1).
    Returns (dict(stride_frames, block_actions), cand_snaps) or None if no usable anchor was found."""
    agent.reset(seed=seed + 777_000)
    env = _restart(te, seed, STRIDE * max_blocks)
    env.resolution = resolution

    stride_frames, raw_actions, cand_snaps = [], [], []
    prev_up, prev_k, last_event = None, 0, -10**6
    for b_idx in range(max_blocks):
        frame = _render_tiled(env)
        stride_frames.append(frame)
        row = env.history[-1]
        members, _ = tower(row, te.goal, te.half)
        k_now = int(members.sum())
        up = row_lifted(row) & ~members
        if prev_up is not None and ((prev_up & ~up & (row['object_hand_contacts'] == 0)).any() or k_now < prev_k):
            last_event = b_idx
        prev_up, prev_k = up, k_now
        after_failure = b_idx - last_event <= 24
        if (b_idx >= 4 and (b_idx % every == 0 or after_failure) and k_now < NUM_STAGES
                and not (row['object_ground_contacts'] > 0).any()):
            held = bool(up.any())
            cand_snaps.append((b_idx, 'onpolicy_df' + ('_after_failure' if after_failure else ''), dict(
                mj_state=_get_mj_state(env), targets=env.targets.copy(), history=list(env.history),
            ), k_now, held, after_failure))
        block = agent.step(frame)
        done = False
        for k in range(STRIDE):
            term, trunc, info = _fast_step(te, block[k])
            raw_actions.append(block[k].copy())
            if term or trunc or info['placed'] >= NUM_STAGES:
                done = True
                break
        if done:
            stride_frames.append(_render_tiled(env))
            break

    cand_snaps = [c for c in cand_snaps if c[0] < len(stride_frames)]
    if not cand_snaps or len(stride_frames) < 5:
        return None
    return dict(stride_frames=np.stack(stride_frames),
                block_actions=_block_actions(raw_actions, len(stride_frames))), cand_snaps


class BatchEncoderAndProber:
    """Encodes RGB frames with frozen StackJEPA, computes 1-step WM predictions, and evaluates probes."""

    def __init__(self, world_model_path, hold_probe_path, contact_probe_path, count_probe_path,
                 action_mean, action_std, device='cuda'):
        import torch
        from assignment.training.planning.count_probe import CountProbe
        from assignment.training.planning.probe import HoldingProbe
        from assignment.training.training.jepa import amp_dtype, load_model

        self.torch = torch
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype()
        self.wm, _ = load_model(world_model_path, device)
        self.hold_probe = HoldingProbe(hold_probe_path, device)
        self.contact_probe = HoldingProbe(contact_probe_path, device)
        self.count_probe = CountProbe(count_probe_path, device)
        a_mean = np.asarray(action_mean, np.float32)
        a_std = np.asarray(action_std, np.float32)
        if len(a_mean) == ACTION_DIM // STRIDE:
            a_mean = np.tile(a_mean, STRIDE)
            a_std = np.tile(a_std, STRIDE)
        self.a_mean = torch.tensor(a_mean, device=self.device)
        self.a_std = torch.tensor(a_std, device=self.device)

    def encode_frames(self, frames_u8, batch_size=128):
        torch = self.torch
        outs = []
        with torch.no_grad():
            for i in range(0, len(frames_u8), batch_size):
                x = torch.from_numpy(np.ascontiguousarray(frames_u8[i:i + batch_size])).to(self.device)[:, None]
                with torch.autocast('cuda', self.amp_dtype, enabled=self.device.type == 'cuda'):
                    z = self.wm.encode(x)[:, 0].float()
                outs.append(z)
        return torch.cat(outs, dim=0)

    def probe_features(self, z_tensor):
        """z_tensor: (T, d) on GPU -> (T, 7) float32 [p_hold, p_contact, p_count(5)]."""
        torch = self.torch
        with torch.no_grad():
            ph = self.hold_probe.prob(z_tensor[:, None]).unsqueeze(-1)
            pc = self.contact_probe.prob(z_tensor[:, None]).unsqueeze(-1)
            pk = self.count_probe.probs(z_tensor)
            return torch.cat([ph, pc, pk], dim=-1).float()

    def wm_one_step_preds(self, z_seq, block_actions):
        """Compute exact 1-step WM prediction z_hat_{t|t-1} for t = 0..T-1 (with z_hat_0 = z_0)."""
        torch = self.torch
        t_len = z_seq.size(0)
        if t_len <= 1:
            return z_seq.clone()
        ctx = self.wm.cfg.context
        acts_norm = (torch.from_numpy(block_actions).to(self.device) - self.a_mean) / self.a_std.clamp(min=1e-6)
        with torch.no_grad(), torch.autocast('cuda', self.amp_dtype, enabled=self.device.type == 'cuda'):
            act_emb = self.wm.action_encoder(acts_norm[None])[0]  # (T, d)
            preds = [z_seq[0:1].float()]
            # Batch windows of length ctx for t >= ctx - 1, handle short prefix t < ctx - 1 directly
            for t in range(1, min(ctx, t_len)):
                p = self.wm.predict(z_seq[:t][None], act_emb[:t][None])[0, -1:].float()
                preds.append(p)
            if t_len > ctx:
                win_z = torch.stack([z_seq[t - ctx:t] for t in range(ctx, t_len)], dim=0)     # (N, ctx, d)
                win_a = torch.stack([act_emb[t - ctx:t] for t in range(ctx, t_len)], dim=0)   # (N, ctx, d)
                out = []
                for i in range(0, len(win_z), 128):
                    out.append(self.wm.predict(win_z[i:i + 128], win_a[i:i + 128])[:, -1].float())
                preds.append(torch.cat(out, dim=0))
        return torch.cat(preds, dim=0)


def _atomic_write_text(path, text):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _stride_pick(i, frac, phase):
    """Deterministic low-discrepancy pick of ~frac of indices i = 0, 1, 2, ... (no global shuffle needed)."""
    return int(np.floor((i + 1) * frac + phase)) > int(np.floor(i * frac + phase))


def _mem_available_gb():
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


class SceneWriter:
    """Renders + encodes spooled scenes (main process: the only GL and CUDA context) and writes per-scene
    outputs: episodes/s{seed}_{r}_{mode}.npz, decoder/s{seed}.npz (sampled RGB/latent pairs) and, last, the
    completion marker scenes/s{seed}.json, then deletes the scene's spool. finalize() assembles manifest.json
    + decoder files."""

    def __init__(self, enc, out_dir, resolution, max_envs=4):
        self.enc = enc
        self.out = Path(out_dir)
        self.ep_dir = self.out / 'episodes'
        self.dec_dir = self.out / 'decoder'
        self.scene_dir = self.out / 'scenes'
        self.resolution = resolution
        self.max_envs = max_envs
        self._envs = OrderedDict()   # seed -> StackTaskEnv with a live renderer (few, long-lived GL contexts)

    def scene_env(self, seed):
        """The scene's env in the main process (renderer for spooled states, physics for on-policy rollouts)."""
        te = self._envs.pop(seed, None)
        if te is None:
            te = _scene_env(seed)
            _restart(te, seed, 1795)
            te.env.resolution = self.resolution
        self._envs[seed] = te
        while len(self._envs) > self.max_envs:
            self._envs.popitem(last=False)[1].close()
        return te

    def release(self, seed):
        te = self._envs.pop(seed, None)
        if te is not None:
            te.close()

    def renderer(self, seed):
        env = self.scene_env(seed).env
        return lambda states: render_states(env, states)

    def _np(self, t):
        return t.cpu().numpy()

    def encode_prefix(self, roll):
        """Prefix latents + a few prefix frames for decoder diversity. Frames can be dropped afterwards."""
        enc = self.enc
        z_seq = enc.encode_frames(roll['stride_frames'])                    # (T, d)
        z_wm_pred = enc.wm_one_step_preds(z_seq, roll['block_actions'])     # (T, d)
        probe_seq = enc.probe_features(z_seq)                               # (T, 7)
        n_t = len(roll['stride_frames'])
        samp_idx = np.arange(0, n_t, max(1, n_t // 6))
        return dict(
            z_seq=self._np(z_seq), z_wm_pred=self._np(z_wm_pred), probe_seq=self._np(probe_seq),
            dec_rgb=roll['stride_frames'][samp_idx], dec_z=self._np(z_seq[samp_idx]),
        )

    def write_episode(self, st, r_idx, mode, pre, anchors, events=None):
        """Write one episode npz; returns (rgb list, z list) of counterfactual frames for the decoder pool."""
        base = st['base']
        seed, subset, layout, g_nom = base['seed'], base['subset'], base['layout'], base['g_nom']
        m_len = len(g_nom)
        n_anc = len(anchors)
        anc_block = np.zeros(n_anc, dtype=np.int32)
        anc_m_star = np.zeros(n_anc, dtype=np.int32)
        anc_k_start = np.zeros(n_anc, dtype=np.int32)
        anc_held = np.zeros(n_anc, dtype=bool)
        anc_mask = np.zeros((n_anc, m_len), dtype=bool)
        anc_g_target = np.repeat(g_nom[None], n_anc, axis=0)               # (A, M, d)
        anc_tags = []
        dec_rgb, dec_z = [], []
        for a_i, anc in enumerate(anchors):
            anc_block[a_i] = anc['block_idx']
            anc_m_star[a_i] = anc['m_star']
            anc_k_start[a_i] = anc['k_start']
            anc_held[a_i] = anc['held_start']
            anc_mask[a_i] = anc['target_mask']
            anc_tags.append(anc['tag'])
            st['tags'][anc['tag']] += 1
            if anc['frames_by_j'] is not None:
                js = sorted(anc['frames_by_j'].keys())
                cf_rgbs = np.stack([anc['frames_by_j'][j] for j in js])
                cf_zs = self._np(self.enc.encode_frames(cf_rgbs))
                anc_g_target[a_i, js] = cf_zs
                dec_rgb.append(cf_rgbs)
                dec_z.append(cf_zs)

        ep_name = f's{seed:06d}_{r_idx:02d}_{mode}.npz'
        _save_npz(
            self.ep_dir / ep_name, compressed=True,
            seed=np.int32(seed),
            subset=subset,
            mode=mode,
            z_init=base['z_init'].astype(np.float16),
            g_nom=g_nom.astype(np.float16),
            stage_id=layout.stage_id.astype(np.int8),
            role_id=layout.role_id.astype(np.int8),
            rel_pos=layout.rel_pos.astype(np.float16),
            hold_mask=layout.hold_mask,
            z_seq=pre['z_seq'].astype(np.float16),
            z_wm_pred=pre['z_wm_pred'].astype(np.float16),
            probe_seq=pre['probe_seq'].astype(np.float16),
            anc_block=anc_block,
            anc_m_star=anc_m_star,
            anc_k_start=anc_k_start,
            anc_held=anc_held,
            anc_mask=anc_mask,
            anc_g_target=anc_g_target.astype(np.float16),
            anc_tags=np.asarray(anc_tags),
        )
        st['records'].append(dict(
            file=f'episodes/{ep_name}', seed=int(seed), subset=subset, mode=mode,
            length=int(len(pre['z_seq'])), subgoals=int(m_len), anchors=int(n_anc),
            anchor_k=[int(k) for k in anc_k_start], **({'events': events} if events else {}),
        ))
        return dec_rgb, dec_z

    def _add_decoder_pool(self, st, rgbs, zs, cap, rng):
        if cap <= 0 or not rgbs:
            return
        cat_rgb = np.concatenate(rgbs, axis=0)
        cat_z = np.concatenate(zs, axis=0)
        if len(cat_rgb) > cap:
            pick = np.sort(rng.choice(len(cat_rgb), cap, replace=False))
            cat_rgb, cat_z = cat_rgb[pick], cat_z[pick]
        st['dec_rgb'].append(cat_rgb)
        st['dec_z'].append(cat_z)

    def add_scene(self, res, subset, cand_index, dec_cap, rng):
        """Render, encode + write the nominal and perturbed rollouts of one spooled scene. The spool is kept
        until finish_scene() has written the completion marker. Returns the in-progress scene state (small:
        latents, records, capped decoder samples)."""
        spool = Path(res['spool'])
        enc = self.enc
        render = self.renderer(res['seed'])
        with np.load(spool / 'nom.npz') as f:
            init_frame, sub_frames = render(f['init_state'])[0], render(f['sub_states'])
        z_init = self._np(enc.encode_frames(init_frame[None])[0])          # (d,)
        g_nom = self._np(enc.encode_frames(sub_frames))                     # (M, d)
        st = dict(base=dict(seed=res['seed'], subset=subset, layout=res['layout'], ref=res['ref'], z_init=z_init,
                            g_nom=g_nom, next_r_idx=len(res['rollouts'])),
                  cand_index=int(cand_index), spool=str(spool), records=[], tags=Counter(), dec_rgb=[], dec_z=[],
                  onpolicy=False)
        dec_rgb = [init_frame[None], sub_frames]
        dec_z = [z_init[None], g_nom]
        for r_idx, meta in enumerate(res['rollouts']):
            roll = load_spooled_rollout(spool, meta, render)
            pre = self.encode_prefix(roll)
            dec_rgb.append(pre['dec_rgb'])
            dec_z.append(pre['dec_z'])
            cf_rgb, cf_z = self.write_episode(st, r_idx, roll['mode'], pre, roll['anchors'],
                                              events=dict(planned=roll['events'], fired=roll['fired']))
            dec_rgb += cf_rgb
            dec_z += cf_z
            del roll
        self._add_decoder_pool(st, dec_rgb, dec_z, dec_cap, rng)
        return st

    def add_onpolicy(self, st, pre, anchors, dec_cap, rng):
        render = self.renderer(st['base']['seed'])
        for anc in anchors:   # the oracle workers return states; render them here
            states_by_j = anc.pop('states_by_j')
            js = sorted(states_by_j)
            anc['frames_by_j'] = dict(zip(js, render(np.stack([states_by_j[j] for j in js]))))
        max_b = max(a['block_idx'] for a in anchors)
        t_keep = max_b + 1
        pre = dict(pre, z_seq=pre['z_seq'][:t_keep], z_wm_pred=pre['z_wm_pred'][:t_keep],
                   probe_seq=pre['probe_seq'][:t_keep])
        cf_rgb, cf_z = self.write_episode(st, st['base']['next_r_idx'], 'onpolicy_df', pre, anchors)
        self._add_decoder_pool(st, [pre['dec_rgb']] + cf_rgb, [pre['dec_z']] + cf_z, dec_cap, rng)
        st['onpolicy'] = True

    def finish_scene(self, st):
        """Write the scene's decoder samples, then its completion marker (durable, last), then drop its spool."""
        seed = st['base']['seed']
        n_dec = 0
        if st['dec_rgb']:
            rgb = np.concatenate(st['dec_rgb'], axis=0)
            z = np.concatenate(st['dec_z'], axis=0).astype(np.float16)
            n_dec = len(rgb)
            _save_npz(self.dec_dir / f's{seed:06d}.npz', rgb=rgb, z=z)
        rec = dict(seed=int(seed), cand_index=st['cand_index'], subset=st['base']['subset'],
                   onpolicy=bool(st['onpolicy']), episodes=st['records'], anchor_tags=dict(st['tags']),
                   decoder_pairs=int(n_dec))
        for d in (self.ep_dir, self.dec_dir):   # the files' directory entries are on disk before the marker
            _fsync_dir(d)
        _atomic_write_text(self.scene_dir / f's{seed:06d}.json', json.dumps(rec))
        _fsync_dir(self.scene_dir)
        shutil.rmtree(st['spool'], ignore_errors=True)
        self.release(seed)
        return rec


def finalize(out_dir, z_mean, z_std, max_decoder_frames, target_scenes, extra=None):
    """Assemble manifest.json, decoder_frames.u8 and decoder_latents.npz from the completed scenes.
    Safe to run at any time (e.g. on a partial run with --finalize-only)."""
    out = Path(out_dir)
    scenes = sorted((json.loads(p.read_text()) for p in (out / 'scenes').glob('s*.json')), key=lambda r: r['seed'])
    episodes = [e for sc in scenes for e in sc['episodes']]
    mode_counts, tag_counts = Counter(e['mode'] for e in episodes), Counter()
    for sc in scenes:
        tag_counts.update(sc['anchor_tags'])

    zs, subsets, n, frame_shape = [], [], 0, None
    tmp_u8 = out / 'decoder_frames.tmp.u8'
    with open(tmp_u8, 'wb') as fo:
        for sc in scenes:
            if not sc['decoder_pairs'] or n >= max_decoder_frames:
                continue
            with np.load(out / 'decoder' / f's{sc["seed"]:06d}.npz') as f:
                k = min(len(f['z']), max_decoder_frames - n)
                rgb = f['rgb'][:k]
                frame_shape = frame_shape or rgb.shape[1:]
                fo.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
                zs.append(f['z'][:k])
            subsets.extend([sc['subset']] * k)
            n += k
    os.replace(tmp_u8, out / 'decoder_frames.u8')
    if n:
        tmp = out / 'decoder_latents.tmp.npz'
        np.savez_compressed(tmp, z=np.concatenate(zs).astype(np.float16), subset=np.asarray(subsets),
                            frame_shape=np.asarray(frame_shape, dtype=np.int32),
                            z_mean=np.asarray(z_mean, np.float32), z_std=np.asarray(z_std, np.float32))
        os.replace(tmp, out / 'decoder_latents.npz')

    failed = sorted(int(p.stem[1:]) for p in (out / 'scenes').glob('s*.failed'))
    manifest = dict(
        schema=SCHEMA,
        complete=len(scenes) >= target_scenes,
        **(extra or {}),
        z_mean=list(map(float, z_mean)),
        z_std=list(map(float, z_std)),
        scenes=len(scenes),
        target_scenes=int(target_scenes),
        train_scenes=sum(sc['subset'] == 'train' for sc in scenes),
        val_scenes=sum(sc['subset'] == 'val' for sc in scenes),
        onpolicy_scenes=sum(sc['onpolicy'] for sc in scenes),
        failed_seeds=failed,
        episodes_total=len(episodes),
        anchors_total=int(sum(e['anchors'] for e in episodes)),
        decoder_pairs=int(n),
        mode_counts=dict(mode_counts),
        anchor_tag_counts=dict(tag_counts),
        episodes=episodes,
    )
    _atomic_write_text(out / 'manifest.json', json.dumps(manifest, indent=1))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True, help='Output directory for RRST dataset')
    p.add_argument('--world-model', type=Path, default=DEFAULT_WORLD_MODEL)
    p.add_argument('--policy', type=Path, default=DEFAULT_POLICY,
                   help='Policy checkpoint (provides action/latent stats and optional on-policy rollouts)')
    p.add_argument('--probe-holding', type=Path, default=DEFAULT_HOLDING_PROBE)
    p.add_argument('--probe-contact', type=Path, default=DEFAULT_CONTACT_PROBE)
    p.add_argument('--probe-count', type=Path, default=DEFAULT_COUNT_PROBE)
    p.add_argument('--scenes', type=int, default=300, help='Number of valid scenes to collect')
    p.add_argument('--start-seed', type=int, default=0)
    p.add_argument('--split', choices=('train', 'test', 'val'), default='train')
    p.add_argument('--allow-val', action='store_true', help='Explicitly permit collecting on val split')
    p.add_argument('--modes', nargs='+', default=['offset', 'swapped', 'slip_drop', 'compound'],
                   choices=['offset', 'swapped', 'slip_drop', 'compound'])
    p.add_argument('--anchors-per-rollout', type=int, default=3)
    p.add_argument('--onpolicy-frac', type=float, default=0.25,
                   help='Fraction of scenes that also collect a closed-loop diffusion-policy rollout')
    p.add_argument('--val-holdout-frac', type=float, default=0.15,
                   help='Fraction of collected scenes reserved as disjoint holdout split for RRST/decoder eval')
    p.add_argument('--every', type=int, default=80)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--max-decoder-frames', type=int, default=40000,
                   help='Max (RGB, latent) pairs saved for training/evaluating LatentRGBDecoder')
    p.add_argument('--workers', type=int, default=12,
                   help='Simulation processes (physics only, no GPU). On a 24-core 8P+16E laptop the measured '
                        'aggregate physics throughput is 978 / 1202 / 1350 / 1460 steps/s at 8 / 12 / 16 / 22 '
                        'processes (power-limited), at ~0.3 GB each')
    p.add_argument('--min-free-gb', type=float, default=4.0,
                   help='Do not start new scenes while system MemAvailable is below this (avoids swap thrashing)')
    p.add_argument('--nice', type=int, default=10, help='Niceness of simulation workers (keeps the desktop responsive)')
    p.add_argument('--max-tasks-per-child', type=int, default=25,
                   help='Recycle each simulation worker after this many jobs (bounds slow leaks, e.g. EGL)')
    p.add_argument('--gpus', default='0')
    p.add_argument('--device', default=None,
                   help='Torch device for encoding / on-policy rollouts (default cuda:<first --gpus>)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume', action='store_true',
                   help='Continue an interrupted run in --out (same data settings; completed scenes are skipped; '
                        '--scenes may be raised to extend a finished dataset)')
    p.add_argument('--finalize-only', action='store_true',
                   help='Only (re)build manifest.json + decoder files from the scenes completed so far')
    args = p.parse_args()

    if args.split == 'val' and not args.allow_val:
        p.error("Refusing --split val without --allow-val to prevent benchmark data leakage; use --split train.")

    import torch
    from concurrent.futures import FIRST_COMPLETED, wait
    import traceback
    from assignment.training.data.signals import scene_split

    for sub in ('episodes', 'decoder', 'scenes'):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    spool_root = args.out / '_spool'

    pol_ckpt = torch.load(args.policy, map_location='cpu', weights_only=False)
    pol_info = pol_ckpt['info']
    del pol_ckpt
    gpus = [int(g) for g in args.gpus.split(',')]
    device = args.device or f'cuda:{gpus[0]}'
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpus[0])

    # Everything that changes what a scene's data looks like; a resumed run must match it exactly.
    settings = dict(
        split=args.split, start_seed=args.start_seed, modes=list(args.modes),
        anchors_per_rollout=args.anchors_per_rollout, onpolicy_frac=args.onpolicy_frac,
        val_holdout_frac=args.val_holdout_frac, every=args.every, resolution=args.resolution,
        seed=args.seed, world_model=str(args.world_model), policy=str(args.policy),
        probe_holding=str(args.probe_holding), probe_contact=str(args.probe_contact),
        probe_count=str(args.probe_count), schema=SCHEMA, perturbations=PERTURBATIONS,
    )
    config_path = args.out / 'collect_config.json'
    if config_path.exists():
        saved = json.loads(config_path.read_text())['settings']
        diff = {k: (saved.get(k), v) for k, v in settings.items() if saved.get(k) != v}
        if diff:
            p.error(f'settings differ from the existing dataset in {args.out} (saved, now): {diff}')
        if not (args.resume or args.finalize_only):
            p.error(f'{args.out} already holds a collection; pass --resume to continue it, or choose a new --out')
    elif (args.out / 'manifest.json').exists():
        p.error(f'{args.out} holds a dataset from an older rrst_data version; choose a new --out')
    _atomic_write_text(config_path, json.dumps(dict(settings=settings, scenes=args.scenes), indent=1))

    def do_finalize():
        m = finalize(args.out, pol_info['z_mean'], pol_info['z_std'], args.max_decoder_frames, args.scenes,
                     extra=dict(split=args.split, world_model=str(args.world_model), policy=str(args.policy),
                                settings=settings))
        print(json.dumps({k: v for k, v in m.items() if k not in ('episodes', 'z_mean', 'z_std', 'settings')},
                         indent=1), flush=True)
        return m

    if args.finalize_only:
        do_finalize()
        return

    # Resume state = the completion markers (written last, after their files were fsync'ed). A marker whose
    # files are missing or empty is dropped. Finished simulations still in the spool (meta.pkl written last by
    # the worker) are encoded instead of simulated again; other leftovers are removed, and those scenes are
    # simulated again (deterministic per seed) and rewritten under the same names.
    done_seeds, bad_markers = set(), 0
    for f in (args.out / 'scenes').glob('s*.json'):
        try:
            rec = json.loads(f.read_text())
            files = [args.out / e['file'] for e in rec['episodes']]
            if rec['decoder_pairs']:
                files.append(args.out / 'decoder' / f's{rec["seed"]:06d}.npz')
            ok = all(x.exists() and x.stat().st_size > 0 for x in files)
        except (OSError, ValueError, KeyError):
            ok = False
        if ok:
            done_seeds.add(int(f.stem[1:]))
        else:
            f.unlink()
            bad_markers += 1
    failed_seeds = {int(f.stem[1:]) for f in (args.out / 'scenes').glob('s*.failed')}
    spooled = []          # finished simulations of scenes that were not written yet
    if spool_root.exists():
        for d in sorted(spool_root.glob('s*')):
            res = None
            if (d / 'meta.pkl').exists() and int(d.name[1:]) not in done_seeds:
                try:
                    with open(d / 'meta.pkl', 'rb') as fh:
                        res = pickle.load(fh)
                except Exception:
                    res = None
            if res is None:
                shutil.rmtree(d, ignore_errors=True)
            else:
                spooled.append(res)
    stale = [f for f in (args.out / 'episodes').glob('s*.npz') if int(f.name[1:7]) not in done_seeds]
    stale += [f for f in (args.out / 'decoder').glob('s*.npz') if int(f.name[1:7]) not in done_seeds]
    stale += list(args.out.glob('*.tmp*')) + list((args.out / 'decoder').glob('*.tmp*'))
    for f in stale:
        f.unlink()
    if done_seeds or failed_seeds or stale or spooled or bad_markers:
        print(f'Resuming {args.out}: {len(done_seeds)} scenes complete, {len(failed_seeds)} failed seeds skipped, '
              f'{len(spooled)} finished simulations reused from the spool, {bad_markers} incomplete markers and '
              f'{len(stale)} leftover files of incomplete scenes removed', flush=True)
    spooled_seeds = {r['seed'] for r in spooled}

    target_n = args.scenes
    # Holdout / on-policy membership is decided per candidate seed index up front (deterministic, no need to
    # know the full collected set), so every scene can be written the moment it is simulated.
    def candidate_seeds():
        i, s = 0, args.start_seed
        while True:
            if scene_split(s) == args.split:
                if s not in done_seeds and s not in failed_seeds and s not in spooled_seeds:
                    yield i, s
                i += 1
            s += 1
    seed_iter = candidate_seeds()
    dec_cap = max(8, args.max_decoder_frames // max(1, target_n))
    onpol_cap = dec_cap // 6 if args.onpolicy_frac > 0 else 0

    if len(done_seeds) >= target_n:
        print(f'{len(done_seeds)} >= {target_n} scenes already complete', flush=True)
        do_finalize()
        return

    print(f'Encoder / probes on {device}...', flush=True)
    enc = BatchEncoderAndProber(
        args.world_model, args.probe_holding, args.probe_contact, args.probe_count,
        pol_info['action_mean'], pol_info['action_std'], device=device,
    )
    writer = SceneWriter(enc, args.out, args.resolution)
    agent = None  # closed-loop DF policy for on-policy prefixes, loaded on first use

    t0 = time.time()
    n_done0 = len(done_seeds)
    n_done = n_done0
    accepted = n_done0      # scenes simulated OK (complete or still waiting for their on-policy rollout)
    n_failed = 0
    inflight = {}           # future -> (kind, info)
    mem_wait_noted = [False]

    def n_scenes_inflight():
        return sum(1 for kind, _ in inflight.values() if kind == 'scene')

    def top_up(pool):
        while True:
            rem = target_n - accepted
            if rem <= 0 or n_scenes_inflight() >= min(args.workers + 2, rem + rem // 10):
                return
            avail = _mem_available_gb()
            if avail is not None and avail < args.min_free_gb:
                if not mem_wait_noted[0]:
                    print(f'  [mem] only {avail:.1f} GB available (< --min-free-gb {args.min_free_gb}); '
                          f'holding back new scenes', flush=True)
                    mem_wait_noted[0] = True
                return
            mem_wait_noted[0] = False
            i, s = next(seed_iter)
            job = (i, s, args.every, args.modes, args.anchors_per_rollout, str(spool_root))
            inflight[pool.submit(collect_scene_worker, job)] = ('scene', (i, s))

    def complete(st):
        nonlocal n_done
        rec = writer.finish_scene(st)
        n_done += 1
        el = time.time() - t0
        eta = el / max(1, n_done - n_done0) * (target_n - n_done)
        avail = _mem_available_gb()
        print(f'  [{n_done}/{target_n}] scene {rec["seed"]} ({rec["subset"]}{", onpolicy" if rec["onpolicy"] else ""}): '
              f'{len(rec["episodes"])} episodes, {sum(e["anchors"] for e in rec["episodes"])} anchors | '
              f'{n_failed} failed | mem avail {avail if avail is not None else float("nan"):.1f} GB | '
              f'{el / 60:.1f} min elapsed, ETA {eta / 60:.1f} min', flush=True)

    def launch_onpolicy(pool, st, rng):
        """Closed-loop DF rollout here (GPU), oracle solves of its anchors in the worker pool."""
        nonlocal agent
        if agent is None:
            from assignment.training.planning.agent import LatentPolicyAgent
            agent = LatentPolicyAgent(args.policy, device=device, world_model=args.world_model,
                                      execute=4, n_steps=10)
        seed = st['base']['seed']
        try:
            out = rollout_onpolicy_prefix(agent, writer.scene_env(seed), seed, args.resolution)
        except Exception:
            print(f'  [warn] on-policy rollout {seed} raised:\n{traceback.format_exc()}', flush=True)
            out = None
        if out is None:
            complete(st)
            return
        prefix, cand_snaps = out
        pre = writer.encode_prefix(prefix)
        del prefix
        job = (seed, cand_snaps, st['base']['ref'], args.anchors_per_rollout)
        inflight[pool.submit(solve_onpolicy_snaps_worker, job)] = ('onpol', dict(st=st, pre=pre, rng=rng))

    def handle_scene(pool, res):
        nonlocal accepted, n_failed
        i_cand, seed = res['i_cand'], res['seed']
        if not res['ok']:
            n_failed += 1
            _atomic_write_text(args.out / 'scenes' / f's{seed:06d}.failed', 'nominal reference failed')
            return
        if accepted >= target_n:
            shutil.rmtree(res['spool'], ignore_errors=True)
            return
        accepted += 1
        subset = 'val' if _stride_pick(i_cand, args.val_holdout_frac, 0.5) else 'train'
        want_onpol = args.onpolicy_frac > 0 and _stride_pick(i_cand, args.onpolicy_frac, 0.6)
        rng = np.random.default_rng([args.seed, seed, 31337])
        st = writer.add_scene(res, subset, i_cand, dec_cap - (onpol_cap if want_onpol else 0), rng)
        if want_onpol:
            launch_onpolicy(pool, st, rng)
        else:
            complete(st)

    print(f'Collecting RRST counterfactual trajectories: {target_n - n_done} more {args.split} scenes '
          f'(target {target_n}, modes={args.modes}, workers={args.workers}) -> {args.out}', flush=True)
    # Simulation workers: one native thread each (numpy/BLAS would otherwise start 24 threads per process),
    # and no GL at all (see the top of this module). This process already imported mujoco with EGL.
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    os.environ['RRST_SIM_WORKER'] = '1'
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init_worker,
                             initargs=(args.nice,),
                             max_tasks_per_child=args.max_tasks_per_child) as pool:
        for res in spooled:       # finished before the last interruption: encode, do not simulate again
            handle_scene(pool, res)
        top_up(pool)
        while inflight or accepted < target_n:
            if not inflight:  # held back by the memory guard
                time.sleep(5)
                top_up(pool)
                continue
            done, _ = wait(list(inflight), timeout=10, return_when=FIRST_COMPLETED)
            for fut in done:
                kind, info = inflight.pop(fut)
                try:
                    res = fut.result()
                except Exception:
                    who = info[1] if kind == 'scene' else info['st']['base']['seed']
                    print(f'  [warn] {kind} job {who} raised:\n{traceback.format_exc()}', flush=True)
                    n_failed += 1
                    if kind == 'scene':
                        _atomic_write_text(args.out / 'scenes' / f's{who:06d}.failed', 'exception')
                        shutil.rmtree(spool_root / f's{who:06d}', ignore_errors=True)
                    else:
                        complete(info['st'])  # keep the scene without its on-policy episode
                    continue

                if kind == 'scene':
                    handle_scene(pool, res)
                else:
                    _, solved = res
                    if solved:
                        writer.add_onpolicy(info['st'], info['pre'], solved, onpol_cap, info['rng'])
                    complete(info['st'])

            if accepted >= target_n:
                for f, (kind, _) in list(inflight.items()):
                    if kind == 'scene' and f.cancel():
                        inflight.pop(f)
            else:
                top_up(pool)

    shutil.rmtree(spool_root, ignore_errors=True)
    print('Assembling manifest + decoder files...', flush=True)
    do_finalize()


if __name__ == '__main__':
    main()
