"""Counterfactual trajectory & subgoal dataset collector for RRST and LatentRGBDecoder.

Generates paired (nominal subgoals G^(0), perturbed prefix trajectory z_{0:t}, counterfactual
oracle subgoals G*(s_t)) strictly on non-val splits (default: --split train) so the 300-scene
val benchmark experiences zero data leakage.

Perturbation families per training scene:
  1. nominal   : Unperturbed scripted trajectory (teaches identity preservation Delta = 0).
  2. offset    : Randomized XY placement offsets on box 1/2/3 (teaches centering future
                 carry_end / post_place onto the actual off-center tower).
  3. swapped   : Permuted box pick order, anchored both mid-carry and post-placement (teaches
                 object-identity permutation: picking box A when box B is already held/stacked).
  4. slip_drop : Grasp contact slips + lateral nudges and mid-transport drops (teaches updating
                 pre_grasp / carry_start onto a displaced box's new table pose + phase regression).
  5. compound  : Combined offset + order swap / slip + OU action noise, plus optional closed-loop
                 diffusion-policy (df) rollouts to match test-time policy state distributions.

Usage:
    python -m assignment.training.planning.rrst_data \\
        --out dataset/rrst/train-cf --scenes 400 --workers 16 --gpus 0
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MUJOCO_EGL_DEVICE_ID', '0')

import mujoco
import numpy as np

from assignment.training.data.cache import ACTION_DIM, STRIDE
from assignment.training.planning.rrst_model import (
    NUM_STAGES, ROLE_CARRY_END, ROLE_CARRY_MID, ROLE_CARRY_START, ROLE_POST_PLACE, ROLE_PRE_GRASP,
    decompose_subgoals,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORLD_MODEL = PROJECT_ROOT / 'checkpoints/stack-baseline/smwm-c3.pt'
DEFAULT_POLICY = PROJECT_ROOT / 'checkpoints/stack-baseline/df-smwm-c1-sigma04.pt'
DEFAULT_HOLDING_PROBE = PROJECT_ROOT / 'checkpoints/probe/holding-mlp-c1.pt'
DEFAULT_CONTACT_PROBE = PROJECT_ROOT / 'checkpoints/probe/contact-mlp-c1.pt'
DEFAULT_COUNT_PROBE = PROJECT_ROOT / 'checkpoints/probe/count5-mlp-c1.pt'


def _init_worker(counter, gpus):
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    gpu = gpus[rank % len(gpus)]
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)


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


def make_counterfactual_oracle(task_env, seed):
    """Build a privileged recovery controller initialized cleanly from the live MuJoCo state.

    Handles:
      - Already-stacked partial towers (including off-center towers without waiting 21 steps)
      - A box currently held in mid-air (keeps fingers closed and carries to actual tower top)
      - Out-of-order towers (reorders remaining candidates around whatever is already stacked/held)
      - Displaced / rotated / tipped boxes (prioritizes upright boxes first, adapts clearance/height)
    """
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.signals import row_lifted, tower

    env = task_env.env
    row = env.history[-1]
    members, _ = tower(row, task_env.goal, task_env.half)
    up = row_lifted(row) & ~members

    pol = ScriptedStackPolicy(env, 'nominal', seed, recovery=True, max_retries=6, max_object_retries=3)
    stable = sorted(np.flatnonzero(members).tolist(), key=lambda i: float(row['object_bounds'][i, 1, 2]))
    held_idxs = np.flatnonzero(up).tolist()
    held = held_idxs[0] if held_idxs else None

    # Sort remaining loose on-table boxes: upright first, then nominal height/mass rank
    rank_map = {obj_i: r for r, obj_i in enumerate(pol.order)}
    remaining = sorted(
        (i for i in range(len(pol.order))
         if i not in stable and i != held and row['object_ground_contacts'][i] == 0),
        key=lambda i: (0 if _is_upright(env, i) else 1, rank_map[i]),
    )
    new_order = stable + ([held] if held is not None else []) + remaining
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

    # Adapt grasp height to live object bounding box if box tipped on its side
    i_cur = pol.index
    live_dz = float(row['object_bounds'][i_cur, 1, 2] - row['object_bounds'][i_cur, 0, 2])
    pol.source = row['object_pose'][i_cur, :3].copy()
    if stable:
        pol.support = stable[-1]
        pol.goal = row['object_pose'][pol.support, :2].copy()
        pol.support_height = float(row['object_bounds'][pol.support, 1, 2])
    else:
        pol.support = None
        pol.goal = np.array([env.config.goal_x, env.config.goal_y])
        pol.support_height = 0.0
    pol.clearance = max(0.18, pol.support_height + live_dz + 0.06)

    if held is not None:
        pos = row['object_pose'][held, :3]
        pol.phase = 'transport' if pos[2] >= pol.clearance - 0.012 else 'lift'
        pol.age = 0

    return pol, len(stable), (held is not None)


def run_nominal_reference(seed, resolution=128, every=80, horizon=1795):
    """Run nominal scripted controller (matching goals.py) and collect init_frame, sub_frames, and prefix."""
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.signals import row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig

    te = StackTaskEnv(TaskConfig(target_count=NUM_STAGES, horizon=horizon, terminate_on_ground=False), seed)
    te.reset(('init', seed))
    env = te.env
    env.resolution = resolution

    pol = ScriptedStackPolicy(env, 'nominal', seed, recovery=True)
    init_frame = _render_tiled(env)

    stage_frames = np.zeros((NUM_STAGES, resolution, 2 * resolution, 3), np.uint8)
    stage_steps = np.full(NUM_STAGES, -1, dtype=np.int32)
    sub_frames, sub_steps, sub_holds, sub_placed = [], [], [], []

    stride_frames = [init_frame]
    raw_actions = []

    for step in range(horizon):
        action, _ = pol.action(env, env.elapsed_steps)
        if action is None:
            break
        _, _, terminated, truncated, info = te.step(action)
        raw_actions.append(action.copy())
        row = env.history[-1]
        is_hold = bool((row_lifted(row) & ~te.members).any())

        if (step + 1) % STRIDE == 0:
            stride_frames.append(_render_tiled(env))

        for k in range(1, min(info['placed'], NUM_STAGES) + 1):
            if stage_steps[k - 1] < 0:
                stage_steps[k - 1] = step + 1
                stage_frames[k - 1] = _render_tiled(env)

        if stage_steps[-1] < 0 and (step + 1) % every == 0:
            sub_frames.append(_render_tiled(env))
            sub_steps.append(step + 1)
            sub_holds.append(is_hold)
            sub_placed.append(int(info['placed']))

        if stage_steps[-1] >= 0:
            sub_frames.append(stage_frames[-1])
            sub_steps.append(int(stage_steps[-1]))
            sub_holds.append(is_hold)
            sub_placed.append(int(info['placed']))
            break
        if terminated or truncated:
            break

    te.close()
    if stage_steps[-1] < 0 or len(sub_frames) < 8:
        return None

    # Trim raw_actions to align with stride_frames
    n_blocks = len(stride_frames) - 1
    block_actions = np.zeros((len(stride_frames), ACTION_DIM), dtype=np.float32)
    if n_blocks > 0:
        block_actions[:n_blocks] = np.asarray(raw_actions[:n_blocks * STRIDE], np.float32).reshape(n_blocks, ACTION_DIM)

    layout = decompose_subgoals(sub_holds)
    return dict(
        seed=seed,
        init_frame=init_frame,
        sub_frames=np.stack(sub_frames),
        sub_steps=np.asarray(sub_steps, np.int32),
        sub_holds=np.asarray(sub_holds, bool),
        sub_placed=np.asarray(sub_placed, np.int32),
        layout=layout,
        stride_frames=np.stack(stride_frames),
        block_actions=block_actions,
    )


def _extract_phase_aligned_subgoals(te, snapshot_states, cf_stages, k_start, held_start, carry_frac_start, layout):
    """Render counterfactual subgoal frames aligned 1-to-1 with nominal layout slots j >= m_star.

    cf_stages: dict s -> dict(start, h0, lower, h1, end) indices into snapshot_states.
    Returns (m_star, target_mask (M,), rendered_frames dict {j: rgb}).
    """
    m_len = len(layout.stage_id)
    target_mask = np.zeros(m_len, dtype=bool)
    chosen_step = {}

    for s in range(k_start, NUM_STAGES):
        if s not in cf_stages:
            return None
        info_s = cf_stages[s]
        j_in_s = np.flatnonzero(layout.stage_id == s)
        if len(j_in_s) == 0:
            continue

        j_pre = [int(j) for j in j_in_s if layout.role_id[j] == ROLE_PRE_GRASP]
        j_hold = [int(j) for j in j_in_s if layout.role_id[j] in (ROLE_CARRY_START, ROLE_CARRY_MID, ROLE_CARRY_END)]
        j_post = [int(j) for j in j_in_s if layout.role_id[j] == ROLE_POST_PLACE]

        # Pre-grasp slots: hand right on top of the box's new table pose just before lift
        pre_step = max(info_s['start'], info_s['h0'] - 15)
        for idx_k, j in enumerate(j_pre):
            if s == k_start and held_start:
                continue  # already past pre_grasp in current mid-air state
            frac = (idx_k + 1) / max(1, len(j_pre))
            st = int(round(info_s['start'] + frac * (pre_step - info_s['start'])))
            chosen_step[j] = np.clip(st, 0, len(snapshot_states) - 1)
            target_mask[j] = True

        # Carry slots: map [carry_start .. carry_end] onto [lift .. hover-centered-over-tower]
        c_start_step = min(info_s['lower'], info_s['h0'] + max(5, (info_s['lower'] - info_s['h0']) // 4))
        c_end_step = info_s['lower']
        for idx_k, j in enumerate(j_hold):
            u = 1.0 if len(j_hold) == 1 else idx_k / float(len(j_hold) - 1)
            if s == k_start and held_start and u < carry_frac_start - 0.15 and idx_k < len(j_hold) - 1:
                continue  # already past early carry
            st = int(round(c_start_step + u * (c_end_step - c_start_step)))
            chosen_step[j] = np.clip(st, 0, len(snapshot_states) - 1)
            target_mask[j] = True

        # Post-place slots: map onto [release+12 .. settle_end]
        p_start_step = min(info_s['end'], info_s['h1'] + 12)
        p_end_step = info_s['end']
        for idx_k, j in enumerate(j_post):
            u = 1.0 if len(j_post) == 1 else idx_k / float(len(j_post) - 1)
            st = int(round(p_start_step + u * (p_end_step - p_start_step)))
            chosen_step[j] = np.clip(st, 0, len(snapshot_states) - 1)
            target_mask[j] = True

    valid_js = sorted(chosen_step.keys())
    if not valid_js:
        return None
    m_star = int(valid_js[0])

    # Render only the unique selected snapshot indices!
    env = te.env
    unique_steps = sorted(set(chosen_step.values()))
    step_to_rgb = {}
    for st in unique_steps:
        mujoco.mj_setState(env.model, env.data, snapshot_states[st], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(env.model, env.data)
        step_to_rgb[st] = _render_tiled(env)

    frames_by_j = {j: step_to_rgb[chosen_step[j]] for j in valid_js}
    return m_star, target_mask, frames_by_j


def run_oracle_from_snapshot(seed, resolution, snap, layout, max_oracle_steps=1550):
    """Restore snapshot `snap` and run counterfactual oracle to 4 stacked boxes; extract subgoal RGBs."""
    from assignment.training.data.signals import row_lifted, tower
    from assignment.training.data.task import StackTaskEnv, TaskConfig

    te = StackTaskEnv(TaskConfig(target_count=NUM_STAGES, horizon=1795, terminate_on_ground=False), seed)
    te.reset(('init', seed))
    env = te.env
    env.resolution = resolution
    _set_mj_state(env, snap['mj_state'], snap['targets'], 0, snap['history'])
    row0 = env.history[-1]
    te.members, _ = tower(row0, te.goal, te.half)
    te.start_count = 0

    oracle, k_start, held_start = make_counterfactual_oracle(te, seed)
    if oracle is None or k_start >= NUM_STAGES:
        te.close()
        return None

    # Estimate carry fraction at start if holding
    carry_frac_start = 0.0
    if held_start:
        pos_xy = row0['object_pose'][oracle.index, :2]
        src_xy = np.asarray(env.config.objects[oracle.index].xy)
        tot_d = float(np.linalg.norm(oracle.goal - src_xy)) + 1e-6
        rem_d = float(np.linalg.norm(oracle.goal - pos_xy))
        carry_frac_start = float(np.clip(1.0 - rem_d / tot_d, 0.0, 0.85))

    snapshot_states = [_get_mj_state(env)]
    cf_stages = {}
    cur_s = k_start
    stage_track = dict(start=0, h0=None, lower=None, h1=None, end=None)
    reached_four = False

    for step_i in range(1, max_oracle_steps + 1):
        prev_cursor = oracle.cursor
        action, label = oracle.action(env, env.elapsed_steps)
        if action is None:
            action = np.zeros(25, dtype=np.float32)
        _, _, term, trunc, info = te.step(action)
        snapshot_states.append(_get_mj_state(env))

        row = env.history[-1]
        is_hold = bool((row_lifted(row) & ~te.members).any())
        phase_name = label.rsplit('/', 1)[-1] if label else 'stop'

        if is_hold:
            if stage_track['h0'] is None:
                stage_track['h0'] = step_i
            stage_track['h1'] = step_i
            if phase_name == 'lower' and stage_track['lower'] is None:
                stage_track['lower'] = step_i

        # Detect completion of stage cur_s
        if (oracle.cursor > prev_cursor and oracle.cursor > cur_s) or (cur_s == NUM_STAGES - 1 and info['count'] >= NUM_STAGES and not is_hold):
            if stage_track['h0'] is None:
                stage_track['h0'] = stage_track['start']
                stage_track['h1'] = step_i
            if stage_track['lower'] is None:
                stage_track['lower'] = stage_track['h1']
            stage_track['end'] = step_i
            cf_stages[cur_s] = dict(stage_track)
            if cur_s == NUM_STAGES - 1 and info['count'] >= NUM_STAGES:
                # Step 8 more hands-free steps so final post_place frame is cleanly retracted
                for _ in range(8):
                    a2, _ = oracle.action(env, env.elapsed_steps)
                    if a2 is None:
                        a2 = np.zeros(25, dtype=np.float32)
                    te.step(a2)
                    snapshot_states.append(_get_mj_state(env))
                cf_stages[cur_s]['end'] = len(snapshot_states) - 1
                reached_four = True
                break
            cur_s = oracle.cursor
            stage_track = dict(start=step_i, h0=None, lower=None, h1=None, end=None)

        # If a retry happened inside oracle on cur_s, reset stage_track to the clean retry attempt!
        if phase_name == 'clear' and stage_track['h0'] is not None and oracle.cursor == cur_s:
            stage_track = dict(start=step_i, h0=None, lower=None, h1=None, end=None)

        if term or trunc:
            break

    if not reached_four or any(s not in cf_stages for s in range(k_start, NUM_STAGES)):
        te.close()
        return None

    aligned = _extract_phase_aligned_subgoals(
        te, snapshot_states, cf_stages, k_start, held_start, carry_frac_start, layout
    )
    te.close()
    if aligned is None:
        return None
    m_star, target_mask, frames_by_j = aligned
    return dict(
        k_start=k_start,
        held_start=held_start,
        m_star=m_star,
        target_mask=target_mask,
        frames_by_j=frames_by_j,
    )


def run_perturbed_prefix_and_anchors(seed, mode, rng_seed, resolution, layout, anchors_per_rollout=3):
    """Run a perturbed prefix rollout of `mode` and branch counterfactual oracle from selected anchors."""
    from assignment.training.data.scripted import ScriptedStackPolicy
    from assignment.training.data.signals import ActionNoise, NoiseSpec, row_lifted, tower
    from assignment.training.data.task import StackTaskEnv, TaskConfig

    rng = np.random.default_rng([seed, rng_seed, 90210])
    te = StackTaskEnv(TaskConfig(target_count=NUM_STAGES, horizon=1200, terminate_on_ground=False), seed)
    te.reset(('init', seed))
    env = te.env
    env.resolution = resolution

    pol = ScriptedStackPolicy(env, 'nominal', seed, recovery=True)

    # Configure perturbation family
    offset_map = {}
    slip_stage = None
    drop_stage = None
    drop_dist = 0.04
    nudge_xy = np.zeros(2)
    noise = ActionNoise(NoiseSpec('ou', 0.04, 0.85), rng.integers(1 << 30))

    if mode == 'offset':
        # Off-center placements (12..28 mm) on stages 0, 1, and/or 2 while keeping tower standing
        for c_idx in range(3):
            ang = float(rng.uniform(0, 2 * np.pi))
            rad = float(rng.uniform(0.012, 0.028 if c_idx == 0 else 0.022))
            offset_map[c_idx] = rad * np.array([np.cos(ang), np.sin(ang)])
    elif mode == 'swapped':
        old = pol.order.copy()
        perm = old.copy()
        # Sample either within-height swap or cross-height swap (excluding picking a box after 3 done)
        i_a = int(rng.choice([0, 1, 2]))
        j_choices = [j for j in range(4) if j != i_a]
        i_b = int(rng.choice(j_choices))
        perm[i_a], perm[i_b] = perm[i_b], perm[i_a]
        pol.order = perm
        pol.profiles.order = perm.copy()
    elif mode == 'slip_drop':
        if rng.random() < 0.5:
            slip_stage = int(rng.choice([0, 1, 2]))
            ang = float(rng.uniform(0, 2 * np.pi))
            nudge_xy = float(rng.uniform(0.012, 0.026)) * np.array([np.cos(ang), np.sin(ang)])
        else:
            drop_stage = int(rng.choice([0, 1, 2]))
            drop_dist = float(rng.uniform(0.04, 0.14))
    elif mode == 'compound':
        # Off-center box 0 + either swapped box 1/2 or slip/drop + stronger OU noise
        ang = float(rng.uniform(0, 2 * np.pi))
        offset_map[0] = float(rng.uniform(0.014, 0.026)) * np.array([np.cos(ang), np.sin(ang)])
        if rng.random() < 0.5:
            old = pol.order.copy()
            old[1], old[2] = old[2], old[1]
            pol.order = old
            pol.profiles.order = old.copy()
        else:
            drop_stage = int(rng.choice([1, 2]))
            drop_dist = float(rng.uniform(0.04, 0.11))
        noise = ActionNoise(NoiseSpec('ou', 0.075, 0.85), rng.integers(1 << 30))

    stride_frames = [_render_tiled(env)]
    raw_actions = []
    candidate_snaps = []  # (block_idx, priority_tag, snap_dict)
    slip_triggered = False
    drop_triggered = False
    max_steps = int(rng.integers(550, 1050))

    for step in range(max_steps):
        # Inject controlled perturbations into scripted controller
        if pol.phase == 'select':
            pol.select(env)
            if pol.done:
                break
            if pol.cursor in offset_map:
                pol.goal = pol.goal + offset_map[pol.cursor]
            if slip_stage is not None and pol.cursor == slip_stage and not slip_triggered:
                pol.closed = pol.open + float(rng.uniform(0.32, 0.52)) * (pol.closed - pol.open)
                pol.source[:2] = pol.source[:2] + nudge_xy
                slip_triggered = True

        if (drop_stage is not None and pol.cursor == drop_stage and not drop_triggered
                and pol.phase == 'transport'):
            pos_xy = env.privileged()['object_pose'][pol.index, :2]
            if np.linalg.norm(pos_xy - pol.goal) < drop_dist:
                pol.release_wrist = env.data.qpos[env.qids[:3]].copy()
                pol.transition(env, 'release', reason='synthetic_drop')
                drop_triggered = True

        action, label = pol.action(env, env.elapsed_steps)
        if action is None:
            break
        # Maintain offset during lower phase as in VariedBoxController
        phase_name = label.rsplit('/', 1)[-1]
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

        noisy_action, _ = noise(action)
        _, _, term, trunc, info = te.step(noisy_action)
        raw_actions.append(noisy_action.copy())

        if (step + 1) % STRIDE == 0:
            b_idx = (step + 1) // STRIDE
            stride_frames.append(_render_tiled(env))
            row = env.history[-1]
            members, _ = tower(row, te.goal, te.half)
            k_now = int(members.sum())
            is_hold = bool((row_lifted(row) & ~members).any())
            any_gnd = bool((row['object_ground_contacts'] > 0).any())

            if not any_gnd and k_now < NUM_STAGES and b_idx >= 3:
                # Prioritize post-settlement, mid-carry of swapped/offset, and post-slip/drop anchors
                tag = None
                if mode == 'swapped' and is_hold and phase_name in ('lift', 'transport'):
                    tag = 'swap_held'
                elif mode in ('swapped', 'offset', 'compound') and not is_hold and k_now >= 1 and phase_name in ('retreat', 'settle', 'clear', 'approach'):
                    tag = f'{mode}_settled_k{k_now}'
                elif mode in ('slip_drop', 'compound') and (slip_triggered or drop_triggered) and not is_hold and row['object_hand_contacts'].sum() == 0:
                    tag = 'post_slip_drop'
                elif b_idx % 8 == 0:
                    tag = 'periodic'

                if tag is not None:
                    candidate_snaps.append((b_idx, tag, dict(
                        mj_state=_get_mj_state(env),
                        targets=env.targets.copy(),
                        history=list(env.history),
                    )))

        if info['placed'] >= NUM_STAGES or term or trunc:
            break

    te.close()
    if not candidate_snaps or len(stride_frames) < 5:
        return None

    # Stratified selection of up to anchors_per_rollout well-spaced anchors preferring high-value tags
    priority = [c for c in candidate_snaps if c[1] != 'periodic']
    pool = priority if len(priority) >= anchors_per_rollout else candidate_snaps
    chosen_indices = np.linspace(0, len(pool) - 1, min(len(pool), anchors_per_rollout * 2), dtype=int)
    seen_b = set()
    ordered_cands = []
    for idx in chosen_indices:
        b_idx, tag, snap = pool[idx]
        if all(abs(b_idx - prev_b) >= 4 for prev_b in seen_b):
            seen_b.add(b_idx)
            ordered_cands.append((b_idx, tag, snap))

    solved_anchors = []
    for b_idx, tag, snap in ordered_cands:
        res = run_oracle_from_snapshot(seed, resolution, snap, layout)
        if res is not None:
            res['block_idx'] = int(b_idx)
            res['tag'] = tag
            solved_anchors.append(res)
            if len(solved_anchors) >= anchors_per_rollout:
                break

    if not solved_anchors:
        return None

    max_b = max(a['block_idx'] for a in solved_anchors)
    stride_frames = stride_frames[:max_b + 1]
    n_blocks = len(stride_frames) - 1
    block_actions = np.zeros((len(stride_frames), ACTION_DIM), dtype=np.float32)
    block_actions[:n_blocks] = np.asarray(raw_actions[:n_blocks * STRIDE], np.float32).reshape(n_blocks, ACTION_DIM)

    return dict(
        mode=mode,
        stride_frames=np.stack(stride_frames),
        block_actions=block_actions,
        anchors=solved_anchors,
    )


def collect_scene_worker(job):
    """Worker entry point: collect nominal reference + perturbed counterfactual rollouts for one scene."""
    seed, resolution, every, modes, anchors_per_rollout = job
    nom = run_nominal_reference(seed, resolution=resolution, every=every)
    if nom is None:
        return dict(seed=seed, ok=False)

    rollouts = []
    # 1. Nominal rollout itself (identity supervision across dense anchors)
    n_nom_T = len(nom['stride_frames'])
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
            frames_by_j=None,  # identical to nom['sub_frames']!
        ))
    rollouts.append(dict(
        mode='nominal',
        stride_frames=nom['stride_frames'],
        block_actions=nom['block_actions'],
        anchors=nom_anchors,
    ))

    # 2. Perturbed counterfactual rollouts
    for r_i, mode in enumerate(modes):
        pert = run_perturbed_prefix_and_anchors(
            seed, mode, rng_seed=r_i + 1, resolution=resolution,
            layout=nom['layout'], anchors_per_rollout=anchors_per_rollout,
        )
        if pert is not None:
            rollouts.append(pert)

    return dict(seed=seed, ok=True, nom=nom, rollouts=rollouts)


def solve_onpolicy_snaps_worker(args_tuple):
    """Worker helper: solve counterfactual oracle targets from candidate on-policy snapshots."""
    seed, resolution, cand_snaps, layout, anchors_per_rollout = args_tuple
    idxs = np.linspace(0, len(cand_snaps) - 1, min(len(cand_snaps), anchors_per_rollout * 2), dtype=int)
    solved = []
    for ii in idxs:
        b_idx, tag, snap = cand_snaps[ii]
        res = run_oracle_from_snapshot(seed, resolution, snap, layout)
        if res is not None:
            res['block_idx'] = int(b_idx)
            res['tag'] = tag
            solved.append(res)
            if len(solved) >= anchors_per_rollout:
                break
    return seed, solved


def collect_onpolicy_prefixes_gpu(seeds_nom_map, policy_path, world_model_path, device, resolution,
                                  anchors_per_rollout=3, pool=None):
    """Run closed-loop Diffusion-Forcing policy on scenes to capture real learner failure states,
    then solve counterfactual oracle targets in parallel across CPU workers."""
    from assignment.training.planning.agent import LatentPolicyAgent
    from assignment.training.data.signals import tower
    from assignment.training.data.task import StackTaskEnv, TaskConfig

    agent = LatentPolicyAgent(policy_path, device=device, world_model=world_model_path, execute=4, n_steps=10)
    prefix_by_seed = {}
    worker_jobs = []
    for seed, nom in seeds_nom_map.items():
        agent.reset(seed=seed + 777_000)
        te = StackTaskEnv(TaskConfig(target_count=NUM_STAGES, horizon=600, terminate_on_ground=False), seed)
        te.reset(('init', seed))
        env = te.env
        env.resolution = resolution

        stride_frames = []
        raw_actions = []
        cand_snaps = []

        for b_idx in range(120):
            frame = _render_tiled(env)
            stride_frames.append(frame)
            if b_idx >= 4 and b_idx % 6 == 0:
                row = env.history[-1]
                members, _ = tower(row, te.goal, te.half)
                k_now = int(members.sum())
                any_gnd = bool((row['object_ground_contacts'] > 0).any())
                if not any_gnd and k_now < NUM_STAGES:
                    cand_snaps.append((b_idx, 'onpolicy_df', dict(
                        mj_state=_get_mj_state(env),
                        targets=env.targets.copy(),
                        history=list(env.history),
                    )))
            block = agent.step(frame)
            done = False
            for k in range(STRIDE):
                _, _, term, trunc, info = te.step(block[k])
                raw_actions.append(block[k].copy())
                if term or trunc or info['placed'] >= NUM_STAGES:
                    done = True
                    break
            if done:
                stride_frames.append(_render_tiled(env))
                break
        te.close()

        valid_snaps = [(b_idx, tag, snap) for (b_idx, tag, snap) in cand_snaps if b_idx < len(stride_frames)]
        if not valid_snaps or len(stride_frames) < 5:
            continue
        prefix_by_seed[seed] = (stride_frames, raw_actions)
        worker_jobs.append((seed, resolution, valid_snaps, nom['layout'], anchors_per_rollout))

    out_by_seed = {}
    if not worker_jobs:
        return out_by_seed

    if pool is not None:
        solved_iter = [fut.result() for fut in as_completed([pool.submit(solve_onpolicy_snaps_worker, j) for j in worker_jobs])]
    else:
        solved_iter = [solve_onpolicy_snaps_worker(j) for j in worker_jobs]

    for seed, solved in solved_iter:
        if solved:
            stride_frames, raw_actions = prefix_by_seed[seed]
            max_b = max(a['block_idx'] for a in solved)
            sf = stride_frames[:max_b + 1]
            nb = len(sf) - 1
            ba = np.zeros((len(sf), ACTION_DIM), dtype=np.float32)
            ba[:nb] = np.asarray(raw_actions[:nb * STRIDE], np.float32).reshape(nb, ACTION_DIM)
            out_by_seed[seed] = dict(mode='onpolicy_df', stride_frames=np.stack(sf), block_actions=ba, anchors=solved)
    return out_by_seed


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
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--gpus', default='0')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    if args.split == 'val' and not args.allow_val:
        p.error("Refusing --split val without --allow-val to prevent benchmark data leakage; use --split train.")

    import torch
    from assignment.training.data.signals import scene_split

    args.out.mkdir(parents=True, exist_ok=True)
    ep_dir = args.out / 'episodes'
    ep_dir.mkdir(parents=True, exist_ok=True)

    pol_ckpt = torch.load(args.policy, map_location='cpu', weights_only=False)
    pol_info = pol_ckpt['info']
    gpus = [int(g) for g in args.gpus.split(',')]
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpus[0])

    # Gather candidate seeds of target split (with ~15% buffer in case a few nominal runs fail)
    target_n = args.scenes
    cand_seeds, cur_s = [], args.start_seed
    while len(cand_seeds) < int(target_n * 1.15) + 8:
        if scene_split(cur_s) == args.split:
            cand_seeds.append(cur_s)
        cur_s += 1

    t0 = time.time()
    ctx = mp.get_context('spawn')
    collected = []
    print(f'Collecting RRST counterfactual trajectories on {target_n} {args.split} scenes '
          f'(modes={args.modes}, workers={args.workers})...', flush=True)

    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init_worker,
                             initargs=(ctx.Value('i', 0), gpus)) as pool:
        cursor = 0
        while len(collected) < target_n and cursor < len(cand_seeds):
            rem = target_n - len(collected)
            batch_step = min(args.workers * 2, rem + max(1, rem // 10))
            need = min(batch_step, len(cand_seeds) - cursor)
            sub_seeds = cand_seeds[cursor:cursor + need]
            cursor += need
            futs = [pool.submit(collect_scene_worker,
                                (s, args.resolution, args.every, args.modes, args.anchors_per_rollout))
                    for s in sub_seeds]
            for fut in as_completed(futs):
                res = fut.result()
                if res['ok'] and len(collected) < target_n:
                    collected.append(res)
                    n_done = len(collected)
                    if n_done % max(1, min(10, target_n // 5)) == 0 or n_done == target_n:
                        n_anc = sum(len(r['anchors']) for sc in collected for r in sc['rollouts'])
                        print(f'  [{n_done}/{target_n}] scenes simulated ({n_anc} anchors, '
                              f'{time.time() - t0:.1f}s)', flush=True)
                if len(collected) >= target_n:
                    for f in futs:
                        f.cancel()
                    break
            while cursor >= len(cand_seeds) and len(collected) < target_n:
                if scene_split(cur_s) == args.split:
                    cand_seeds.append(cur_s)
                cur_s += 1

        collected.sort(key=lambda r: r['seed'])

        # Optional closed-loop diffusion-policy rollouts on a subset of scenes (oracle solves run in worker pool)
        n_onpol = int(round(len(collected) * args.onpolicy_frac))
        if n_onpol > 0:
            rng_op = np.random.default_rng(args.seed + 42)
            op_indices = sorted(rng_op.choice(len(collected), n_onpol, replace=False).tolist())
            op_map = {collected[i]['seed']: collected[i]['nom'] for i in op_indices}
            print(f'Collecting closed-loop diffusion-policy counterfactual rollouts on {n_onpol} scenes...', flush=True)
            op_res = collect_onpolicy_prefixes_gpu(
                op_map, args.policy, args.world_model, f'cuda:{gpus[0]}',
                args.resolution, args.anchors_per_rollout, pool=pool,
            )
            for sc in collected:
                if sc['seed'] in op_res:
                    sc['rollouts'].append(op_res[sc['seed']])

    # Deterministic scene-disjoint train / holdout_val split within the collected scenes
    rng = np.random.default_rng(args.seed)
    all_seeds = [sc['seed'] for sc in collected]
    n_val = max(1, int(round(len(all_seeds) * args.val_holdout_frac))) if len(all_seeds) >= 4 else 0
    val_seeds = set(rng.choice(all_seeds, n_val, replace=False).tolist()) if n_val > 0 else set()

    print(f'Encoding frames & probe features on cuda:{gpus[0]}...', flush=True)
    enc = BatchEncoderAndProber(
        args.world_model, args.probe_holding, args.probe_contact, args.probe_count,
        pol_info['action_mean'], pol_info['action_std'], device=f'cuda:{gpus[0]}',
    )

    dec_rgb_list, dec_z_list, dec_subset_list = [], [], []
    per_scene_frame_cap = max(8, args.max_decoder_frames // max(1, len(collected)))

    episode_records = []
    mode_counts = Counter()
    tag_counts = Counter()

    for sc in collected:
        seed = sc['seed']
        subset = 'val' if seed in val_seeds else 'train'
        nom = sc['nom']
        layout = nom['layout']

        z_init = enc.encode_frames(nom['init_frame'][None])[0]              # (d,)
        g_nom = enc.encode_frames(nom['sub_frames'])                        # (M, d)
        m_len, d_dim = g_nom.shape

        # Collect diverse (RGB, latent) pairs for LatentRGBDecoder from this scene
        scene_rgbs = [nom['init_frame'][None], nom['sub_frames']]
        scene_zs = [z_init[None].cpu().numpy(), g_nom.cpu().numpy()]

        for r_idx, roll in enumerate(sc['rollouts']):
            z_seq = enc.encode_frames(roll['stride_frames'])                # (T, d)
            z_wm_pred = enc.wm_one_step_preds(z_seq, roll['block_actions']) # (T, d)
            probe_seq = enc.probe_features(z_seq)                           # (T, 7)

            # Sample a few prefix frames for decoder diversity
            step_stride = max(1, len(roll['stride_frames']) // 6)
            samp_idx = np.arange(0, len(roll['stride_frames']), step_stride)
            scene_rgbs.append(roll['stride_frames'][samp_idx])
            scene_zs.append(z_seq[samp_idx].cpu().numpy())

            anchors = roll['anchors']
            n_anc = len(anchors)
            anc_block = np.zeros(n_anc, dtype=np.int32)
            anc_m_star = np.zeros(n_anc, dtype=np.int32)
            anc_k_start = np.zeros(n_anc, dtype=np.int32)
            anc_held = np.zeros(n_anc, dtype=bool)
            anc_mask = np.zeros((n_anc, m_len), dtype=bool)
            anc_g_target = np.repeat(g_nom.cpu().numpy()[None], n_anc, axis=0)  # (A, M, d)
            anc_tags = []

            for a_i, anc in enumerate(anchors):
                anc_block[a_i] = anc['block_idx']
                anc_m_star[a_i] = anc['m_star']
                anc_k_start[a_i] = anc['k_start']
                anc_held[a_i] = anc['held_start']
                anc_mask[a_i] = anc['target_mask']
                anc_tags.append(anc['tag'])
                tag_counts[anc['tag']] += 1

                if anc['frames_by_j'] is not None:
                    js = sorted(anc['frames_by_j'].keys())
                    cf_rgbs = np.stack([anc['frames_by_j'][j] for j in js])
                    cf_zs = enc.encode_frames(cf_rgbs).cpu().numpy()
                    for k_j, j in enumerate(js):
                        anc_g_target[a_i, j] = cf_zs[k_j]
                    scene_rgbs.append(cf_rgbs)
                    scene_zs.append(cf_zs)

            ep_name = f's{seed:06d}_{r_idx:02d}_{roll["mode"]}.npz'
            np.savez_compressed(
                ep_dir / ep_name,
                seed=np.int32(seed),
                subset=subset,
                mode=roll['mode'],
                z_init=z_init.cpu().numpy().astype(np.float16),
                g_nom=g_nom.cpu().numpy().astype(np.float16),
                stage_id=layout.stage_id.astype(np.int8),
                role_id=layout.role_id.astype(np.int8),
                rel_pos=layout.rel_pos.astype(np.float16),
                hold_mask=layout.hold_mask,
                z_seq=z_seq.cpu().numpy().astype(np.float16),
                z_wm_pred=z_wm_pred.cpu().numpy().astype(np.float16),
                probe_seq=probe_seq.cpu().numpy().astype(np.float16),
                anc_block=anc_block,
                anc_m_star=anc_m_star,
                anc_k_start=anc_k_start,
                anc_held=anc_held,
                anc_mask=anc_mask,
                anc_g_target=anc_g_target.astype(np.float16),
                anc_tags=np.asarray(anc_tags),
            )
            mode_counts[roll['mode']] += 1
            episode_records.append(dict(
                file=f'episodes/{ep_name}',
                seed=int(seed),
                subset=subset,
                mode=roll['mode'],
                length=int(len(z_seq)),
                subgoals=int(m_len),
                anchors=int(n_anc),
            ))

        # Cap per-scene decoder samples and append
        cat_rgb = np.concatenate(scene_rgbs, axis=0)
        cat_z = np.concatenate(scene_zs, axis=0)
        if len(cat_rgb) > per_scene_frame_cap:
            pick = rng.choice(len(cat_rgb), per_scene_frame_cap, replace=False)
            cat_rgb, cat_z = cat_rgb[pick], cat_z[pick]
        dec_rgb_list.append(cat_rgb)
        dec_z_list.append(cat_z.astype(np.float16))
        dec_subset_list.extend([subset] * len(cat_rgb))

    # Write decoder dataset arrays (memmap uint8 frames + compressed latents/metadata)
    dec_rgbs = np.concatenate(dec_rgb_list, axis=0)
    dec_zs = np.concatenate(dec_z_list, axis=0)
    dec_subsets = np.asarray(dec_subset_list)
    dec_mm = np.memmap(args.out / 'decoder_frames.u8', dtype=np.uint8, mode='w+', shape=dec_rgbs.shape)
    dec_mm[:] = dec_rgbs[:]
    dec_mm.flush()
    np.savez_compressed(
        args.out / 'decoder_latents.npz',
        z=dec_zs,
        subset=dec_subsets,
        frame_shape=np.asarray(dec_rgbs.shape[1:], dtype=np.int32),
        z_mean=np.asarray(pol_info['z_mean'], np.float32),
        z_std=np.asarray(pol_info['z_std'], np.float32),
    )

    manifest = dict(
        schema='rrst-counterfactual-v1',
        split=args.split,
        world_model=str(args.world_model),
        policy=str(args.policy),
        z_mean=pol_info['z_mean'],
        z_std=pol_info['z_std'],
        scenes=len(collected),
        train_scenes=len(collected) - len(val_seeds),
        val_scenes=len(val_seeds),
        episodes_total=len(episode_records),
        anchors_total=int(sum(r['anchors'] for r in episode_records)),
        decoder_pairs=int(len(dec_rgbs)),
        mode_counts=dict(mode_counts),
        anchor_tag_counts=dict(tag_counts),
        wall_seconds=round(time.time() - t0, 1),
        episodes=episode_records,
    )
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != 'episodes'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
