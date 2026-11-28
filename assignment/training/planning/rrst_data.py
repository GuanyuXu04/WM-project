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

Pipeline (reground_data-style: workers write their own outputs, only metadata crosses processes):
  * simulation workers (CPU, no torch) spool each rollout's frames to <out>/_spool/ as soon as it is
    simulated, so a worker never holds more than one rollout of frames;
  * the main process (the only CUDA context) encodes spooled scenes with the frozen world model + probes,
    writes episodes/, decoder/ samples and, last, the completion marker scenes/s{seed}.json;
  * --resume skips completed scenes; the run ends by assembling manifest.json + decoder_frames.u8 /
    decoder_latents.npz (also available any time via --finalize-only).

Usage:
    python -m assignment.training.planning.rrst_data \\
        --out dataset/rrst/train-cf --scenes 400 --workers 12 --gpus 0 --resume
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MUJOCO_EGL_DEVICE_ID', '0')

import mujoco
import numpy as np

from assignment.training.data.cache import ACTION_DIM, STRIDE
from assignment.training.planning.rrst_layout import (
    NUM_STAGES, ROLE_CARRY_END, ROLE_CARRY_MID, ROLE_CARRY_START, ROLE_POST_PLACE, ROLE_PRE_GRASP,
    decompose_subgoals,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORLD_MODEL = PROJECT_ROOT / 'checkpoints/stack-baseline/smwm-c3.pt'
DEFAULT_POLICY = PROJECT_ROOT / 'checkpoints/stack-baseline/df-smwm-c1-sigma04.pt'
DEFAULT_HOLDING_PROBE = PROJECT_ROOT / 'checkpoints/probe/holding-mlp-c1.pt'
DEFAULT_CONTACT_PROBE = PROJECT_ROOT / 'checkpoints/probe/contact-mlp-c1.pt'
DEFAULT_COUNT_PROBE = PROJECT_ROOT / 'checkpoints/probe/count5-mlp-c1.pt'


def _init_worker(counter, gpus, nice=0):
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    gpu = gpus[rank % len(gpus)]
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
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


def _save_npz(path, **arrays):
    """Uncompressed, atomic npz write (spool files are read back once and deleted)."""
    tmp = path.with_name(path.name[:-len('.npz')] + '.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _spool_rollout(path, roll):
    """Write one rollout's frames (prefix + counterfactual subgoal frames) to disk; return its small metadata."""
    arrays = dict(stride_frames=roll['stride_frames'], block_actions=roll['block_actions'])
    anchors = []
    for a_i, anc in enumerate(roll['anchors']):
        frames_by_j = anc.get('frames_by_j')
        if frames_by_j is not None:
            js = sorted(frames_by_j)
            arrays[f'a{a_i}_js'] = np.asarray(js, np.int32)
            arrays[f'a{a_i}_frames'] = np.stack([frames_by_j[j] for j in js])
        anchors.append({k: v for k, v in anc.items() if k != 'frames_by_j'} | dict(has_frames=frames_by_j is not None))
    _save_npz(path, **arrays)
    return dict(mode=roll['mode'], file=path.name, anchors=anchors)


def load_spooled_rollout(spool_dir, meta):
    with np.load(Path(spool_dir) / meta['file']) as f:
        roll = dict(mode=meta['mode'], stride_frames=f['stride_frames'], block_actions=f['block_actions'])
        anchors = []
        for a_i, am in enumerate(meta['anchors']):
            anc = {k: v for k, v in am.items() if k != 'has_frames'}
            anc['frames_by_j'] = (dict(zip(f[f'a{a_i}_js'].tolist(), f[f'a{a_i}_frames']))
                                  if am['has_frames'] else None)
            anchors.append(anc)
    roll['anchors'] = anchors
    return roll


def collect_scene_worker(job):
    """Worker entry point: nominal reference + perturbed counterfactual rollouts for one scene.

    Like reground_data, the worker writes its own (large) outputs to disk and returns only metadata:
    every rollout is spooled to `spool_root/s{seed}/` as soon as it is simulated and then freed, so a
    worker holds at most one rollout of uint8 frames. Workers never import torch; the main process
    encodes spooled scenes on the GPU and deletes the spool."""
    seed, resolution, every, modes, anchors_per_rollout, spool_root = job
    spool = Path(spool_root) / f's{seed:06d}'
    if spool.exists():
        shutil.rmtree(spool)
    spool.mkdir(parents=True)
    nom = run_nominal_reference(seed, resolution=resolution, every=every)
    if nom is None:
        shutil.rmtree(spool, ignore_errors=True)
        return dict(seed=seed, ok=False)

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
    _save_npz(spool / 'nom.npz', init_frame=nom['init_frame'], sub_frames=nom['sub_frames'])
    metas = [_spool_rollout(spool / 'r00.npz', dict(
        mode='nominal', stride_frames=nom['stride_frames'], block_actions=nom['block_actions'], anchors=nom_anchors))]
    layout = nom['layout']
    del nom

    # 2. Perturbed counterfactual rollouts (episode index r = position among the successful rollouts)
    for r_i, mode in enumerate(modes):
        pert = run_perturbed_prefix_and_anchors(
            seed, mode, rng_seed=r_i + 1, resolution=resolution,
            layout=layout, anchors_per_rollout=anchors_per_rollout,
        )
        if pert is not None:
            metas.append(_spool_rollout(spool / f'r{len(metas):02d}.npz', pert))
        del pert

    return dict(seed=seed, ok=True, spool=str(spool), layout=layout, rollouts=metas)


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


def rollout_onpolicy_prefix(agent, seed, resolution, max_blocks=120):
    """Closed-loop Diffusion-Forcing policy rollout of one scene (main process: GPU policy, CPU physics).

    Captures real learner failure states as oracle anchor candidates. Returns
    (dict(stride_frames, block_actions), cand_snaps) or None if no usable anchor was found."""
    from assignment.training.data.signals import tower
    from assignment.training.data.task import StackTaskEnv, TaskConfig

    agent.reset(seed=seed + 777_000)
    te = StackTaskEnv(TaskConfig(target_count=NUM_STAGES, horizon=600, terminate_on_ground=False), seed)
    te.reset(('init', seed))
    env = te.env
    env.resolution = resolution

    stride_frames, raw_actions, cand_snaps = [], [], []
    for b_idx in range(max_blocks):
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

    cand_snaps = [c for c in cand_snaps if c[0] < len(stride_frames)]
    if not cand_snaps or len(stride_frames) < 5:
        return None
    nb = len(stride_frames) - 1
    block_actions = np.zeros((len(stride_frames), ACTION_DIM), dtype=np.float32)
    block_actions[:nb] = np.asarray(raw_actions[:nb * STRIDE], np.float32).reshape(nb, ACTION_DIM)
    return dict(stride_frames=np.stack(stride_frames), block_actions=block_actions), cand_snaps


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
    tmp.write_text(text)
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
    """Encodes spooled scenes on the GPU (main process) and writes per-scene outputs:
    episodes/s{seed}_{r}_{mode}.npz, decoder/s{seed}.npz (sampled RGB/latent pairs) and, last, the
    completion marker scenes/s{seed}.json. finalize() assembles manifest.json + decoder files."""

    def __init__(self, enc, out_dir):
        self.enc = enc
        self.out = Path(out_dir)
        self.ep_dir = self.out / 'episodes'
        self.dec_dir = self.out / 'decoder'
        self.scene_dir = self.out / 'scenes'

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

    def write_episode(self, st, r_idx, mode, pre, anchors):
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
        np.savez_compressed(
            self.ep_dir / ep_name,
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
        """Encode + write the nominal and perturbed rollouts of one spooled scene, then delete its spool.
        Returns the in-progress scene state (small: latents, records, capped decoder samples)."""
        spool = Path(res['spool'])
        enc = self.enc
        with np.load(spool / 'nom.npz') as f:
            init_frame, sub_frames = f['init_frame'], f['sub_frames']
        z_init = self._np(enc.encode_frames(init_frame[None])[0])          # (d,)
        g_nom = self._np(enc.encode_frames(sub_frames))                     # (M, d)
        st = dict(base=dict(seed=res['seed'], subset=subset, layout=res['layout'], z_init=z_init, g_nom=g_nom,
                            next_r_idx=len(res['rollouts'])),
                  cand_index=int(cand_index), records=[], tags=Counter(), dec_rgb=[], dec_z=[], onpolicy=False)
        dec_rgb = [init_frame[None], sub_frames]
        dec_z = [z_init[None], g_nom]
        for r_idx, meta in enumerate(res['rollouts']):
            roll = load_spooled_rollout(spool, meta)
            pre = self.encode_prefix(roll)
            dec_rgb.append(pre['dec_rgb'])
            dec_z.append(pre['dec_z'])
            cf_rgb, cf_z = self.write_episode(st, r_idx, roll['mode'], pre, roll['anchors'])
            dec_rgb += cf_rgb
            dec_z += cf_z
            del roll
        self._add_decoder_pool(st, dec_rgb, dec_z, dec_cap, rng)
        shutil.rmtree(spool, ignore_errors=True)
        return st

    def add_onpolicy(self, st, pre, anchors, dec_cap, rng):
        max_b = max(a['block_idx'] for a in anchors)
        t_keep = max_b + 1
        pre = dict(pre, z_seq=pre['z_seq'][:t_keep], z_wm_pred=pre['z_wm_pred'][:t_keep],
                   probe_seq=pre['probe_seq'][:t_keep])
        cf_rgb, cf_z = self.write_episode(st, st['base']['next_r_idx'], 'onpolicy_df', pre, anchors)
        self._add_decoder_pool(st, [pre['dec_rgb']] + cf_rgb, [pre['dec_z']] + cf_z, dec_cap, rng)
        st['onpolicy'] = True

    def finish_scene(self, st):
        """Write the scene's decoder samples, then its completion marker (atomic, last)."""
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
        _atomic_write_text(self.scene_dir / f's{seed:06d}.json', json.dumps(rec))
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
        schema='rrst-counterfactual-v1',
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
                   help='Simulation processes. MuJoCo physics is CPU-bound; on a 24-core 8P+16E laptop, '
                        'aggregate throughput peaks around 12 and drops beyond that')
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
        probe_count=str(args.probe_count),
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

    # Resume state = the completion markers. Leftovers of scenes that never completed are removed; those
    # scenes are simulated again (deterministic per seed) and rewritten under the same names.
    done_seeds = {int(f.stem[1:]) for f in (args.out / 'scenes').glob('s*.json')}
    failed_seeds = {int(f.stem[1:]) for f in (args.out / 'scenes').glob('s*.failed')}
    shutil.rmtree(spool_root, ignore_errors=True)
    stale = [f for f in (args.out / 'episodes').glob('s*.npz') if int(f.name[1:7]) not in done_seeds]
    stale += [f for f in (args.out / 'decoder').glob('s*.npz') if int(f.name[1:7]) not in done_seeds]
    stale += list(args.out.glob('*.tmp*')) + list((args.out / 'decoder').glob('*.tmp*'))
    for f in stale:
        f.unlink()
    if done_seeds or failed_seeds or stale:
        print(f'Resuming {args.out}: {len(done_seeds)} scenes complete, {len(failed_seeds)} failed seeds skipped, '
              f'{len(stale)} leftover files of incomplete scenes removed', flush=True)

    target_n = args.scenes
    # Holdout / on-policy membership is decided per candidate seed index up front (deterministic, no need to
    # know the full collected set), so every scene can be written the moment it is simulated.
    def candidate_seeds():
        i, s = 0, args.start_seed
        while True:
            if scene_split(s) == args.split:
                if s not in done_seeds and s not in failed_seeds:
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
    writer = SceneWriter(enc, args.out)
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
            job = (s, args.resolution, args.every, args.modes, args.anchors_per_rollout, str(spool_root))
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
            out = rollout_onpolicy_prefix(agent, seed, args.resolution)
        except Exception:
            print(f'  [warn] on-policy rollout {seed} raised:\n{traceback.format_exc()}', flush=True)
            out = None
        if out is None:
            complete(st)
            return
        prefix, cand_snaps = out
        pre = writer.encode_prefix(prefix)
        del prefix
        job = (seed, args.resolution, cand_snaps, st['base']['layout'], args.anchors_per_rollout)
        inflight[pool.submit(solve_onpolicy_snaps_worker, job)] = ('onpol', dict(st=st, pre=pre, rng=rng))

    print(f'Collecting RRST counterfactual trajectories: {target_n - n_done} more {args.split} scenes '
          f'(target {target_n}, modes={args.modes}, workers={args.workers}) -> {args.out}', flush=True)
    # Simulation workers: one native thread each (numpy/BLAS would otherwise start 24 threads per process).
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init_worker,
                             initargs=(ctx.Value('i', 0), gpus, args.nice),
                             max_tasks_per_child=args.max_tasks_per_child) as pool:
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
                    i_cand, seed = info
                    if not res['ok']:
                        n_failed += 1
                        _atomic_write_text(args.out / 'scenes' / f's{seed:06d}.failed', 'nominal reference failed')
                        continue
                    if accepted >= target_n:
                        shutil.rmtree(res['spool'], ignore_errors=True)
                        continue
                    accepted += 1
                    subset = 'val' if _stride_pick(i_cand, args.val_holdout_frac, 0.5) else 'train'
                    want_onpol = args.onpolicy_frac > 0 and _stride_pick(i_cand, args.onpolicy_frac, 0.6)
                    rng = np.random.default_rng([args.seed, seed, 31337])
                    st = writer.add_scene(res, subset, i_cand, dec_cap - (onpol_cap if want_onpol else 0), rng)
                    if want_onpol:
                        launch_onpolicy(pool, st, rng)
                    else:
                        complete(st)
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
