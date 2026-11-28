"""Closed-loop evaluation of the latent policy and goal-conditioned planner.

Usage:
    python -m assignment.training.planning.evaluate --run-name test --candidates 32
"""
import argparse
from collections import Counter, defaultdict
import json
import multiprocessing as mp
import os
import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess
import time

import numpy as np

from assignment.training.planning.compare import mean_se, t_ci

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = PROJECT_ROOT / 'checkpoints/stack-baseline/df-smwm-c1-sigma04.pt'
DEFAULT_WORLD_MODEL = PROJECT_ROOT / 'checkpoints/stack-baseline/smwm-c3.pt'
DEFAULT_GOALS = PROJECT_ROOT / 'checkpoints/stack-baseline/goals-every80.npz'

# Reproducibility note: physics and agent inference are bit-exact run to run, but MuJoCo's default
# 4x-MSAA + shadow rendering on NVIDIA EGL is not (re-rendering an identical state gives +-1 pixel
# jitter, amplified by the closed loop). Every deterministic alternative tested (2x/0x MSAA,
# compositing, supersampling, other GL backends) shifts the encoder latents 20-30x more than that
# jitter and measurably hurts the planners, so the original rendering is kept and run-to-run
# variation is handled statistically (see compare.py).

# Base planners and their failure-recovery variants (<base>-recover, see GoalPlanningAgent).
BASE_GOAL_KINDS = ('goal', 'goal-fwd', 'act', 'goal-act', 'rrst-fwd')
RECOVER_BASES = ('goal', 'goal-fwd', 'act', 'goal-act')
KINDS = ('df',) + BASE_GOAL_KINDS + tuple(f'{b}-recover' for b in RECOVER_BASES)
DEFAULT_PROBES = (PROJECT_ROOT / 'checkpoints/probe/holding-mlp-c1.pt',
                  PROJECT_ROOT / 'checkpoints/probe/contact-mlp-c1.pt')
DEFAULT_COUNT_PROBE = PROJECT_ROOT / 'checkpoints/probe/count5-mlp-c1.pt'
DEFAULT_RRST_UPDATER = PROJECT_ROOT / 'checkpoints/rrst/updater/model.pt'
DEFAULT_RRST_DECODER = PROJECT_ROOT / 'checkpoints/rrst/decoder/model.pt'
SWITCH_TYPES = ('advance', 'skip', 'catch_up', 'recover_grasp', 'recover_sync', 'policy_on',
                'rrst_regress', 'rrst_sync', 'oracle_sync')


def parse_kind(kind):
    """'goal-fwd-recover' -> ('goal-fwd', True); 'goal' -> ('goal', False)."""
    if kind.endswith('-recover'):
        return kind[:-len('-recover')], True
    return kind, False


def is_goal_kind(kind):
    return parse_kind(kind)[0] in BASE_GOAL_KINDS


_worker = {}
_goals = {}
_deterministic_configured = False


def code_version():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                               cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ('-dirty' if dirty else '')


def _die_with_parent():
    """Linux: have the kernel SIGKILL this worker as soon as the parent process dies, whatever the
    reason (Ctrl-C, closed terminal, kill -9, crash), so no orphan keeps holding GPU memory."""
    try:
        import ctypes
        libc = ctypes.CDLL('libc.so.6', use_errno=True)
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        if os.getppid() == 1:  # parent already gone before prctl took effect
            os._exit(1)
    except OSError:
        pass


def init_worker(counter, gpus):
    # Ctrl-C reaches the whole process group; let only the parent react to it. It then terminates
    # the workers itself, instead of each worker dying mid-CUDA/EGL call with its own traceback.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _die_with_parent()
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    gpu = gpus[rank % len(gpus)]
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    torch.set_num_threads(1)


def make_agent(kind, checkpoint, world_model, config):
    global _deterministic_configured
    if not _deterministic_configured:
        import torch
        # Fixed shapes on one GPU already give bit-identical inference; torch's strict deterministic
        # mode only costs ~15-20% agent time. Kept behind --strict-det for debugging.
        torch.backends.cudnn.benchmark = False
        if os.environ.get('EVAL_STRICT_DET') == '1':
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
        _deterministic_configured = True
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in _worker:
        _worker.clear()
        from assignment.training.planning.agent import GoalPlanningAgent, LatentPolicyAgent
        base, recover = parse_kind(kind)
        if recover and base not in RECOVER_BASES:
            raise NotImplementedError(f'failure recovery is not supported for {base} yet')
        kwargs = dict(config)
        if world_model:
            kwargs.setdefault('world_model', world_model)
        if base == 'df':
            _worker[key] = LatentPolicyAgent(checkpoint, 'cuda', **kwargs)
        elif base in BASE_GOAL_KINDS:
            if base == 'rrst-fwd':
                kwargs['scoring'] = 'forward'
                kwargs['rrst'] = True
            elif base in ('act', 'goal-act'):
                kwargs['scoring'] = 'action'
            elif base.endswith('-fwd'):
                kwargs['scoring'] = 'forward'
            else:
                kwargs['scoring'] = 'endpoint'
            if recover:
                kwargs['recover'] = True
            _worker[key] = GoalPlanningAgent(checkpoint, 'cuda', **kwargs)
        else:
            raise ValueError(kind)
    return _worker[key]


def scene_goal_frames(path, seed):
    if _goals.get('path') != path:
        with np.load(path) as f:
            _goals.clear()
            _goals.update(path=path, data={k: f[k] for k in f.files})
            _goals['row'] = {s: i for i, s in enumerate(_goals['data']['seeds'].tolist())}
    d, i = _goals['data'], _goals['row'][seed]
    if 'sub_frames' not in d:
        raise ValueError(f"{path} has no dense subgoals; regenerate with goals.py --every N")
    return d['sub_frames'][i, :d['sub_count'][i]], d['init_frames'][i]


# Video annotation of the active-subgoal panel.
FLASH = 4  # frames a recovery event stays highlighted
EVENT_STYLE = (  # (event, border colour, label), highest priority first
    ('rrst_regress', (235, 130, 40), 'RRST-REGRESS'),
    ('rrst_sync', (40, 210, 180), 'RRST-SYNC'),
    ('recover_sync', (40, 200, 90), 'SYNC'),
    ('recover_grasp', (220, 60, 40), 'RECOVER'),
    ('catch_up', (40, 110, 230), 'CATCH-UP'),
)


def goal_panel(agent, goal_frames):
    """Active subgoal image annotated with 'm=<index>/<last>' and, for rrst-fwd / -recover planners,
    decoded live subgoal (when rrst_dec is loaded), probe state H/C/k, and switch highlights."""
    from PIL import Image, ImageDraw
    idx = min(agent.index, len(goal_frames) - 1)
    if getattr(agent, 'rrst', False) and getattr(agent, 'rrst_dec', None) is not None:
        panel = agent.rrst_dec.decode_uint8(agent.goals[idx]).copy()
    else:
        panel = goal_frames[idx].copy()
    color, label = None, ''
    if getattr(agent, 'rrst', False):
        h_flag = int(bool(agent._fwd_H))
        c_flag = int(bool(agent._rec_C))
        k_val = getattr(agent, 'k_real', 0)
        gh_tag = 'HOLD' if (agent.goal_hold_fwd and agent.goal_hold_fwd[idx]) else 'FREE'
        sh = getattr(agent, 'rrst_shift_ratio', 0.0)
        label = f'RRST {gh_tag} H{h_flag}C{c_flag} k={k_val} dG={sh:.2f}'
        for ev, col, lab in EVENT_STYLE:
            k = agent.last_event.get(ev)
            if k is not None and agent.calls - 1 - k < FLASH:
                color, label = col, f'{label} {lab}'
                break
    elif getattr(agent, 'recover', False):
        h_flag = int(bool(agent._fwd_H))
        c_flag = int(bool(agent._rec_C))
        k_val = getattr(agent, 'k_real', 0)
        gh_tag = 'HOLD' if (agent.goal_hold_fwd and agent.goal_hold_fwd[idx]) else 'FREE'
        label = f'{gh_tag} H{h_flag}C{c_flag} k={k_val}'
        if agent.mode == 'exhausted':
            color, label = (150, 60, 200), f'EXHAUSTED-POLICY H{h_flag}C{c_flag} k={k_val}'
            panel = (panel * .45).astype(np.uint8)
        elif agent.mode == 'policy_place':
            color, label = (40, 200, 90), f'POLICY-PLACE H{h_flag}C{c_flag} k={k_val}'
            panel = (panel * .65).astype(np.uint8)
        else:
            for ev, col, lab in EVENT_STYLE:
                k = agent.last_event.get(ev)
                if k is not None and agent.calls - 1 - k < FLASH:
                    color, label = col, f'{label} {lab}'
                    break
    if color:
        b = 3
        panel[:b], panel[-b:], panel[:, :b], panel[:, -b:] = color, color, color, color
    img = Image.fromarray(panel)
    draw = ImageDraw.Draw(img)
    text = f'm={agent.index}/{len(goal_frames) - 1} {label}'.rstrip()
    x0, y0, x1, y1 = draw.textbbox((5, 4), text)
    draw.rectangle((x0 - 2, y0 - 1, x1 + 2, y1 + 1), fill=(0, 0, 0))
    draw.text((5, 4), text, fill=color or (255, 255, 255))
    return np.asarray(img)


def hand_state(row, members):
    """Ground-truth (holding, contact) of the current state, same definitions as the probe labels."""
    from assignment.training.data.signals import row_hand_parts, row_lifted
    return (bool((row_lifted(row) & ~members).any()),
            bool(((row_hand_parts(row)[0] >= 2) & ~members).any()))


_goal_labels = {}


def scene_goal_labels(path, seed):
    """(hold, contact) ground truth of one scene's subgoals (goal_labels.py output)."""
    if _goal_labels.get('path') != path:
        from assignment.training.planning.goal_labels import load_goal_labels
        _goal_labels.clear()
        _goal_labels.update(path=path, data=load_goal_labels(path))
    return _goal_labels['data'][int(seed)]


def log_frame(lat, step, z, row, members):
    """Record one agent frame: latent + privileged state labels at the moment the frame was rendered."""
    from assignment.training.data.signals import row_hand_parts, row_lifted
    parts = row_hand_parts(row)[0]
    lifted = row_lifted(row) & ~members
    lat['z'].append(z.detach().float().cpu().numpy().astype(np.float16))
    lat['step'].append(step)
    lat['holding'].append(bool(lifted.any()))                    # some non-structure box is held in the air
    lat['contact'].append(bool(((parts >= 2) & ~members).any()))  # >=2 hand parts press a non-structure box
    lat['lifted'].append(lifted)
    lat['hand_contact'].append(row['object_hand_contacts'] > 0)
    lat['hand_parts'].append(parts.astype(np.int8))
    lat['member'].append(np.asarray(members, bool).copy())


def save_latents(path, lat, found, kind, seed, sample_seed, goals):
    """One .npz per episode. Arrays over agent frames (every STRIDE env steps):
      z (T, d) float16 raw encoder latent; step (T,) env step of the frame (same clock as events);
      holding / contact (T,) bool episode-level labels; lifted / hand_contact / member (T, K) bool and
      hand_parts (T, K) int8 per object. Plus event_step / event_type / event_object (signals.events),
      goals (M, d) float16 subgoal latents for goal kinds, and scene_seed / sample_seed / kind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.stack(v) if k in ('z', 'lifted', 'hand_contact', 'hand_parts', 'member') else np.asarray(v)
              for k, v in lat.items()}
    if goals is not None:
        arrays['goals'] = goals.float().cpu().numpy().astype(np.float16)
    np.savez_compressed(
        path, **arrays,
        event_step=np.asarray([e['step'] for e in found], np.int32),
        event_type=np.asarray([e['event'] for e in found]),
        event_object=np.asarray([e['object'] for e in found], np.int32),
        scene_seed=seed, sample_seed=sample_seed, kind=kind)


def seed_globals(episode_seed):
    """Seed ALL global RNGs so any library code that touches them is deterministic."""
    import random as _random
    np.random.seed(int(episode_seed) % (2**32))
    _random.seed(int(episode_seed))
    import sys
    torch = sys.modules.get('torch')  # env-only worker processes never load torch
    if torch is None:
        return
    torch.manual_seed(int(episode_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(episode_seed))


class EpisodeEnv:
    """Environment side of one evaluation episode: physics, rendering and all privileged bookkeeping.

    Drive it with observe() -> (frame, truth) at every block boundary and act(block) -> done, which
    runs the block's STRIDE control steps; result() then closes the env and returns the env-side
    fields of the episode record. Holds no agent, so it can live in a separate (CPU) process."""

    def __init__(self, seed, task_kwargs, resolution):
        from assignment.training.data.task import StackTaskEnv, TaskConfig
        import hashlib
        import mujoco
        self.seed = seed
        self.task = TaskConfig(**task_kwargs)
        self.env = StackTaskEnv(self.task, seed)
        self.env.reset(('init', seed))
        self.env.env.resolution = resolution
        # Running digest of (physics state, frame, action) at every replanning step (diagnostic: two
        # episodes followed the same trajectory iff their traces match).
        self.trace = hashlib.md5()
        self.state_buf = np.empty(mujoco.mj_stateSize(self.env.env.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        self.max_placed, self.first_placement, self.ground, self.info, self.success = 0, None, 0, {}, False
        self.touched = self.lifted = 0
        self.stage_steps = []
        # Full privileged object trajectory for the offline event labeler (env.history keeps only 31 rows).
        self.obj_rows = [{k: v for k, v in self.env.env.history[-1].items() if k.startswith('object_')}]
        self.step_i, self.done, self.frame = 0, False, None
        self.start = time.time()

    def observe(self):
        """Render the current frame; also returns the ground-truth hand state (holding, contact)."""
        import mujoco
        self.frame = np.concatenate(list(self.env.env.render()), axis=1)
        mujoco.mj_getState(self.env.env.model, self.env.env.data, self.state_buf, mujoco.mjtState.mjSTATE_INTEGRATION)
        return self.frame, hand_state(self.env.env.history[-1], self.env.members)

    def act(self, block):
        """Run one block (STRIDE control steps, fewer at the horizon or on termination). Returns done."""
        from assignment.training.data.cache import STRIDE
        from assignment.training.data.signals import row_hand_parts, row_lifted
        self.trace.update(self.state_buf.tobytes())
        self.trace.update(self.frame.tobytes())
        self.trace.update(np.ascontiguousarray(block).tobytes())
        env = self.env
        for k in range(STRIDE):
            step = self.step_i
            _, _, terminated, truncated, self.info = env.step(block[k])
            info = self.info
            while len(self.stage_steps) < info['placed']:
                self.stage_steps.append(step + 1)
            self.ground += info['ground']
            row = env.env.history[-1]
            self.obj_rows.append({k2: v for k2, v in row.items() if k2.startswith('object_')})
            self.touched += bool((row_hand_parts(row)[0] >= 2).any())
            self.lifted += bool((row_lifted(row) & ~env.members).any())
            if info['placed'] > self.max_placed and self.first_placement is None:
                self.first_placement = step + 1
            self.max_placed = max(self.max_placed, info['placed'])
            self.step_i += 1
            if terminated or truncated:
                self.success = bool(info['success'])
                self.done = True
                break
            if self.step_i >= self.task.horizon:
                self.done = True
                break
        return self.done

    def result(self):
        """Close the env; returns (env-side episode fields, signals.events list)."""
        from assignment.training.data.signals import events
        truth = {k: np.stack([r[k] for r in self.obj_rows]) for k in self.obj_rows[0]}
        found = events(truth, self.env.goal, self.env.half)
        self.env.close()
        info = self.info
        return dict(scene_seed=self.seed, success=self.success, steps=self.step_i, max_placed=int(self.max_placed),
                    final_count=int(info.get('count', 0)), first_placement_step=self.first_placement,
                    ground_falls=int(self.ground), grasp_steps=int(self.touched), lifted_steps=int(self.lifted),
                    stage_steps=self.stage_steps, event_counts=event_counts(found),
                    events=[dict(step=int(e['step']), event=e['event'], object=int(e['object'])) for e in found],
                    trace=self.trace.hexdigest()), found


def agent_info(agent, kind, n_goals, found, total_steps):
    """Agent-side fields of the episode record (goal kinds only)."""
    from cube_pick.env import DT
    from assignment.training.data.cache import STRIDE
    if not is_goal_kind(kind):
        return {}
    goal_info = dict(goal_index=agent.index, goals=n_goals,
                     plan_trace=[list(t) for t in agent.trace],
                     plan_stats=plan_stats(agent.trace, found, total_steps),
                     goal_events=[{'step': e['step'], 'video_frame': e['step'] // STRIDE,
                                   'video_time': round(e['step'] * DT, 1),
                                   **{k: v for k, v in e.items() if k != 'step'}}
                                  for e in agent.goal_events],
                     # [step, m, real_m, r_prev, r_m, r_next, r1_m, tstar_m], see agent._log_reach
                     reach_trace=agent.reach_trace,
                     # [step, m, j_off, h_star, ratio_star, motion_sel, motion_med, motion_rank,
                     #  reach_sel, reach_any], see agent._log_select
                     select_trace=agent.select_trace)
    sw = Counter(e['type'] for e in agent.goal_events)
    goal_info['plan_stats']['switches'] = {t: int(sw[t]) for t in SWITCH_TYPES}
    if getattr(agent, 'recover', False):
        goal_info.update(
            stage_carry=agent.stage_carry,
            # [step, m, mode, H, C, k_real, p_hold, p_contact] per agent frame
            recover_trace=agent.recover_trace)
    if getattr(agent, 'rrst', False):
        goal_info.update(
            # [step, m, H, C, k_tower, shift_ratio, gate] per agent frame
            rrst_trace=agent.rrst_trace)
    if getattr(agent, 'oracle_trace', None):
        # one row per oracle query (--oracle-goals), see agent.oracle_update
        goal_info.update(oracle_trace=agent.oracle_trace)
    return goal_info


def episode_record(env_fields, goal_info, sample_seed, agent_s, seconds):
    """Assemble one report.json episode entry (same key order as always)."""
    r = dict(scene_seed=env_fields['scene_seed'], sample_seed=sample_seed, success=env_fields['success'],
             steps=env_fields['steps'], max_placed=env_fields['max_placed'], **goal_info)
    r.update({k: v for k, v in env_fields.items() if k not in r})
    r.update(agent_s=round(agent_s, 1), seconds=round(seconds, 1))
    return r


def reset_agent(agent, kind, config, goals, seed, episode_seed):
    """Start an episode; returns the scene's subgoal frames (None for non-goal kinds)."""
    if not is_goal_kind(kind):
        agent.reset(episode_seed)
        return None
    goal_frames, init_frame = scene_goal_frames(goals, seed)
    agent.reset(goal_frames, init_frame, episode_seed)
    return goal_frames


def write_episode_video(video, frames):
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.recording import write_video
    Path(video).parent.mkdir(parents=True, exist_ok=True)
    write_video(Path(video), [f[None] for f in frames], STRIDE)


def run_episode(job):
    """One full episode in this process (the 'proc' engine: one episode per worker process)."""
    kind, checkpoint, world_model, config, seed, task_kwargs, resolution, video, goals, sample_seed, latents = job
    episode_seed = seed + 1_000_000 * sample_seed
    seed_globals(episode_seed)
    agent = make_agent(kind, checkpoint, world_model, config)
    goal_frames = reset_agent(agent, kind, config, goals, seed, episode_seed)
    ep = EpisodeEnv(seed, task_kwargs, resolution)
    frames, agent_s = [], 0.
    lat = defaultdict(list)  # per-frame latents + privileged labels (--save-latents)
    while True:
        frame, _ = ep.observe()
        t0 = time.time()
        block = agent.step(frame)
        agent_s += time.time() - t0
        if latents:
            log_frame(lat, ep.step_i, agent.last_z, ep.env.env.history[-1], ep.env.members)
        if video:
            frames.append(frame if goal_frames is None else
                          np.concatenate([frame, goal_panel(agent, goal_frames)], axis=0))
        if ep.act(block):
            break
    env_fields, found = ep.result()
    if latents:
        save_latents(latents, lat, found, kind, seed, sample_seed,
                     agent.goals if goal_frames is not None else None)
    if video:
        write_episode_video(video, frames)
    goal_info = agent_info(agent, kind, len(goal_frames) if goal_frames is not None else 0, found,
                           env_fields['steps'])
    return episode_record(env_fields, goal_info, sample_seed, agent_s, time.time() - ep.start)


def _env_worker(conn, gpu, task_kwargs, resolution, oracle_refs=None):
    """vec engine: one CPU process running EpisodeEnv episodes on request (physics + EGL rendering).
    With oracle_refs (--oracle-goals), also answers ('oracle',) with privileged oracle subgoal frames."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _die_with_parent()
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    ep = None
    oracle = None
    if oracle_refs:
        from assignment.training.planning.oracle_goals import OracleWorker
        oracle = OracleWorker(oracle_refs)
    while True:
        msg = conn.recv()
        if msg[0] == 'reset':
            _, seed, episode_seed = msg
            seed_globals(episode_seed)
            ep = EpisodeEnv(seed, task_kwargs, resolution)
            if oracle is not None:
                oracle.start(seed)
            conn.send(('obs',) + ep.observe())
        elif msg[0] == 'oracle':
            conn.send(('oracle', oracle.query(ep.env)))
        elif msg[0] == 'act':
            if ep.act(msg[1]):
                fields, found = ep.result()
                if oracle is not None:
                    oracle.close()
                conn.send(('done', fields, found))
                ep = None
            else:
                conn.send(('obs',) + ep.observe())
        else:  # 'close'
            break


class VecRunner:
    """vec engine: plans n_envs concurrent episodes in shared GPU batches (planning/vec.py) in this
    process, while n_envs CPU worker processes (_env_worker) step and render their environments.

    Every round, each running episode contributes its current frame; frames are encoded in one batch,
    each agent updates its own state (observe), all chunks are planned in one batch (plan_batch), and
    each env executes its next block. A finished slot immediately starts the next scene."""

    def __init__(self, kind, checkpoint, world_model, config, n_envs, gpu, task, resolution, goals,
                 compile=True, ctx=None, oracle=None):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        from assignment.training.planning import vec
        self.vec = vec
        self.kind, self.config, self.goals, self.n = kind, config, goals, n_envs
        # oracle: None, or dict(refs=cache path, mode='apply'|'log', every=rounds, sync_index=bool)
        self.oracle = oracle
        template = make_agent(kind, checkpoint, world_model, config)
        if not vec.supported(template):
            raise ValueError(f'--engine vec does not support {type(template).__name__}; use --engine proc')
        if compile:
            vec.compile_networks(template)
        self.agents = [template] + [template.clone() for _ in range(n_envs - 1)]
        ctx = ctx or mp.get_context('spawn')
        self.conns, self.procs = [], []
        for _ in range(n_envs):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_env_worker, daemon=True,
                               args=(child, gpu, task, resolution, oracle['refs'] if oracle else None))
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)

    def _start(self, slot, i, job):
        _, _, _, _, seed, _, _, video, _, sample_seed, _ = job
        episode_seed = seed + 1_000_000 * sample_seed
        goal_frames = reset_agent(self.agents[slot], self.kind, self.config, self.goals, seed, episode_seed)
        self.conns[slot].send(('reset', seed, episode_seed))
        return dict(i=i, sample_seed=sample_seed, goal_frames=goal_frames, video=video, frames=[],
                    agent_s=0., start=time.time())

    def _finish(self, slot, st, fields, found):
        agent = self.agents[slot]
        if st['video']:
            write_episode_video(st['video'], st['frames'])
        gf = st['goal_frames']
        goal_info = agent_info(agent, self.kind, len(gf) if gf is not None else 0, found, fields['steps'])
        return episode_record(fields, goal_info, st['sample_seed'], st['agent_s'], time.time() - st['start'])

    def run(self, jobs):
        """Yields (job index, episode record) as episodes finish."""
        import torch
        pending = list(enumerate(jobs))[::-1]
        slots = {}
        for slot in range(self.n):
            if pending:
                slots[slot] = self._start(slot, *pending.pop())
        rnd = 0
        while slots:
            obs = {}
            for slot in list(slots):
                msg = self.conns[slot].recv()
                while msg[0] == 'done':
                    yield slots[slot]['i'], self._finish(slot, slots.pop(slot), msg[1], msg[2])
                    if not pending:
                        msg = None
                        break
                    slots[slot] = self._start(slot, *pending.pop())
                    msg = self.conns[slot].recv()
                if msg is not None:
                    obs[slot] = msg[1:]  # (frame, truth)
            if not obs:
                continue
            order = sorted(obs)
            agents = [self.agents[s] for s in order]
            rnd += 1
            if self.oracle and rnd % self.oracle['every'] == 0:
                self._oracle_round([s for s in order if self.agents[s].calls >= 4])
            t0 = time.time()
            with torch.no_grad():
                zs = self.vec.encode_batch(agents, np.stack([obs[s][0] for s in order]), self.n)
                need = [k for k, z in enumerate(zs) if agents[k].observe(z)]
                plans = dict(zip(need, self.vec.plan_batch([agents[k] for k in need], self.n))) if need else {}
                blocks = [a.act(*plans.get(k, (None, None))) for k, a in enumerate(agents)]
            share = (time.time() - t0) / len(order)
            for k, s in enumerate(order):
                st = slots[s]
                st['agent_s'] += share
                if st['video']:
                    frame, gf = obs[s][0], st['goal_frames']
                    st['frames'].append(frame if gf is None else
                                        np.concatenate([frame, goal_panel(agents[k], gf)], axis=0))
                self.conns[s].send(('act', blocks[k]))

    def _oracle_round(self, due):
        """Ask every due env (in parallel) for oracle subgoals of its current state, then apply / log them in
        its agent before this round's observe(), so the agent advances and plans on the refreshed subgoals."""
        import torch
        for s in due:
            self.conns[s].send(('oracle',))
        replies = {s: self.conns[s].recv()[1] for s in due}
        with torch.no_grad():
            for s, res in replies.items():
                agent = self.agents[s]
                z_star = agent._encode(res['frames']) if res.get('ok') else None
                agent.oracle_update(res, z_star, apply=self.oracle['mode'] == 'apply',
                                    sync_index=self.oracle['sync_index'])

    def close(self, kill=False):
        for conn, proc in zip(self.conns, self.procs):
            if not kill:
                try:
                    conn.send(('close',))
                except (OSError, BrokenPipeError):
                    pass
            proc.join(0 if kill else 5)
            if proc.is_alive():
                proc.kill()
                proc.join(1)


def plan_stats(trace, found, total_steps):
    """Env steps and replans per planning mode. trace: agent.trace entries (step, index, mode, _)."""
    from assignment.training.planning.agent import MODES
    steps = dict.fromkeys(MODES, 0)
    for k, (t, _, mode, _) in enumerate(trace):
        steps[mode] += (trace[k + 1][0] if k + 1 < len(trace) else total_steps) - t
    plans = Counter(m for _, _, m, _ in trace)
    return dict(steps=steps, plans={m: int(plans[m]) for m in MODES})


def total_plan_stats(results):
    """Summed plan_stats over episodes, plus each mode's share of all env steps."""
    rs = [r['plan_stats'] for r in results if r.get('plan_stats') and 'switches' in r['plan_stats']]
    if not rs:
        return None
    modes = rs[0]['steps']
    out = dict(steps={m: sum(r['steps'].get(m, 0) for r in rs) for m in modes},
               plans={m: sum(r['plans'].get(m, 0) for r in rs) for m in modes},
               switches={t: sum(r['switches'].get(t, 0) for r in rs) for t in SWITCH_TYPES})
    total = sum(out['steps'].values()) or 1
    out['step_share'] = {m: round(v / total, 4) for m, v in out['steps'].items()}
    return out


def event_counts(found):
    """Count of every signals.EVENTS type (zeros included) in one episode's event list."""
    from assignment.training.data.signals import EVENTS
    c = Counter(e['event'] for e in found)
    return {k: int(c[k]) for k in EVENTS}


def total_events(results):
    from assignment.training.data.signals import EVENTS
    return {k: int(sum(r['event_counts'][k] for r in results if 'event_counts' in r)) for k in EVENTS}


def summarize(results, target):
    n = len(results)
    hist = Counter(min(r['max_placed'], target) for r in results)
    return dict(
        episodes=n,
        success=sum(r['success'] for r in results) / n,
        reached={f'placed>={k}': sum(r['max_placed'] >= k for r in results) / n for k in range(1, target + 1)},
        max_placed_hist={str(k): hist[k] for k in sorted(hist)},
        grasped=sum(r['grasp_steps'] > 0 for r in results) / n,
        lifted=sum(r['lifted_steps'] >= 5 for r in results) / n,
        mean_max_placed=float(np.mean([r['max_placed'] for r in results])),
        mean_max_placed_se=mean_se([r['max_placed'] for r in results])[1],
        mean_max_placed_ci95=list(t_ci([r['max_placed'] for r in results], .95)),
        mean_steps_success=(float(np.mean([r['steps'] for r in results if r['success']]))
                            if any(r['success'] for r in results) else None),
        ground_fall_episodes=sum(r['ground_falls'] > 0 for r in results) / n,
        event_totals=total_events(results),
        plan_stats=total_plan_stats(results),
    )


def build_agent_config(args):
    """Build agent kwargs from CLI args, including only params relevant to the kind."""
    config = {}
    if is_goal_kind(args.kind):
        config['candidates'] = args.candidates
        config['tau'] = args.tau
    base, recover = parse_kind(args.kind)
    if recover:
        config['probe_holding'] = str(args.probe_holding)
        config['probe_contact'] = str(args.probe_contact)
        config['probe_count'] = str(args.probe_count)
        config['recover_settle_steps'] = args.recover_settle_steps
        config['recover_stall_steps'] = args.recover_stall_steps
        config['recover_place_steps'] = args.recover_place_steps
    elif base == 'rrst-fwd':
        config['probe_holding'] = str(args.probe_holding)
        config['probe_contact'] = str(args.probe_contact)
        config['probe_count'] = str(args.probe_count)
        config['rrst_updater'] = str(args.rrst_updater)
        if args.rrst_decoder is not None:
            config['rrst_decoder'] = str(args.rrst_decoder)
        config['rrst_alpha'] = args.rrst_alpha
    elif base in ('goal-fwd', 'act', 'goal-act'):
        config['probe_holding'] = str(args.probe_holding)
    if base in ('act', 'goal-act'):
        config['act_perp_clip'] = args.act_perp_clip
        config['act_prog_cap'] = args.act_prog_cap
    if is_goal_kind(args.kind) and (args.stage_drop or args.stage_gain or args.stage_log):
        config['probe_holding'] = str(args.probe_holding)
        config['probe_count'] = str(args.probe_count)
        config['stage_drop'] = args.stage_drop
        config['stage_gain'] = args.stage_gain
        config['stage_gamma'] = args.stage_gamma
    if args.generate is not None:
        config['generate'] = args.generate
    config['execute'] = args.execute
    config['n_steps'] = args.n_steps
    return config


def fmt_eta(seconds):
    if seconds < 60:
        return f'{int(seconds)}s'
    if seconds < 3600:
        return f'{int(seconds // 60)}m{int(seconds % 60):02d}s'
    return f'{int(seconds // 3600)}h{int(seconds % 3600 // 60):02d}m'


def _kill_workers(pool, timeout=5.):
    """Stop all pool workers now (in-flight episodes are discarded): SIGTERM, then SIGKILL."""
    procs = list((getattr(pool, '_processes', None) or {}).values())
    for p in procs:
        if p.is_alive():
            p.terminate()
    deadline = time.time() + timeout
    for p in procs:
        p.join(max(0., deadline - time.time()))
        if p.is_alive():
            p.kill()
            p.join(1.)


def _write_atomic(path, text):
    """Write via a temp file + rename so a kill mid-write never leaves a truncated file."""
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


_commit = []


def save_outputs(out_dir, per_seed_results, target, kind, agent_config, seeds, task, interrupted=False,
                 status=None):
    """Write result.txt and report.json from whatever results have been collected.

    status: 'running' (checkpoint after each finished episode), 'interrupted', or 'complete'.
    """
    status = status or ('interrupted' if interrupted else 'complete')
    if not _commit:
        _commit.append(code_version())
    sample_seeds = list(per_seed_results.keys())
    seed_summaries = []
    for ss in sample_seeds:
        results = [r for r in per_seed_results[ss] if r is not None]
        if results:
            seed_summaries.append(summarize(results, target))
        else:
            seed_summaries.append(None)

    all_results = [r for results in per_seed_results.values() for r in results if r is not None]
    if not all_results:
        return
    overall = summarize(all_results, target)

    from assignment.training.data.signals import EVENTS
    short = dict(grasp_attempt='attempt', grasp_failure='g_fail', placement='place', ground_fall='gnd_fall')
    names = [short.get(k, k) for k in EVENTS]
    header = (f'{"seed":>6}  {"episodes":>8}  {">=1":>6}  {">=2":>6}  {">=3":>6}  {"4":>6}  {"Grasp":>6}  '
              f'{"mean_box":>8}  {"±SE":>6}  {"95% CI":>14}' + ''.join(f'  {m:>8}' for m in names))
    sep = '-' * len(header)

    def line(name, summ):
        r = summ['reached']
        lo, hi = summ['mean_max_placed_ci95']
        ev = summ['event_totals']
        return (f'{name:>6}  {summ["episodes"]:>8}  {r["placed>=1"]:>6.3f}  {r["placed>=2"]:>6.3f}  '
                f'{r["placed>=3"]:>6.3f}  {r[f"placed>={target}"]:>6.3f}  {summ["grasped"]:>6.3f}  '
                f'{summ["mean_max_placed"]:>8.3f}  {summ["mean_max_placed_se"]:>6.3f}  '
                f'[{lo:5.2f}, {hi:5.2f}]' + ''.join(f'  {ev[k]:>8d}' for k in EVENTS) + '\n')

    text = ''
    if status == 'running':
        text += f'# PARTIAL (still running: {len(all_results)} episodes finished)\n'
    elif status == 'interrupted':
        text += f'# PARTIAL (interrupted: {len(all_results)} episodes finished)\n'
    text += header + '\n' + sep + '\n'
    for ss, summ in zip(sample_seeds, seed_summaries):
        if summ is not None:
            text += line(ss, summ)
    if len(sample_seeds) > 1:
        text += sep + '\n' + line('all', overall)
    ps = overall.get('plan_stats')
    if ps:
        sh = ps['step_share']
        text += ('\nPlan modes (share of env steps): '
                 + '  '.join(f'{m}={sh[m]:.3f}' for m in ps['steps'])
                 + '\n  switches: ' + '  '.join(f'{t}={v}' for t, v in ps['switches'].items())
                 + '\n  (per-episode timeline: report.json episodes[*].goal_events)\n')
    text += ('\nmean_box ±SE / 95% CI: uncertainty of the mean (t-interval). Two runs differ only if their\n'
             'difference is resolved: python -m assignment.training.planning.compare RUN_A RUN_B\n'
             'Event columns: cumulative signals.events() counts over all episodes of that row.\n')
    _write_atomic(out_dir / 'result.txt', text)

    report = dict(
        commit=_commit[0], kind=kind, config=agent_config,
        seeds=[seeds[0], seeds[-1]] if seeds else [], task=task,
        status=status, interrupted=status != 'complete', completed_episodes=len(all_results),
        summary=overall,
        seed_summaries=[s for s in seed_summaries if s is not None],
        episodes=all_results,
    )
    _write_atomic(out_dir / 'report.json', json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser(description='Closed-loop evaluation of the goal-conditioned planner.')
    p.add_argument('--run-name', required=True, help='Name for this evaluation run')

    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument('--world-model', type=Path, default=DEFAULT_WORLD_MODEL)
    p.add_argument('--goals', type=Path, default=DEFAULT_GOALS)

    p.add_argument('--kind', choices=KINDS, default='goal',
                   help='Planner; a -recover suffix adds closed-loop slip/stall subgoal recovery')
    p.add_argument('--candidates', type=int, default=16, help='Candidate chunks per replanning step (goal kinds)')
    p.add_argument('--execute', type=int, default=1, help='Blocks to execute per replanning step')
    p.add_argument('--generate', type=int, default=None, help='Blocks to generate per candidate (default: policy horizon)')
    p.add_argument('--n-steps', type=int, default=10, help='Diffusion sampling steps')
    p.add_argument('--tau', type=float, default=0.25, help='Goal advancement threshold (goal kinds)')
    p.add_argument('--act-perp-clip', type=float, default=0.75,
                   help='act kind: saturation radius kappa (in sqrt(gap)) on transverse state offset e0_perp')
    p.add_argument('--act-prog-cap', type=float, default=0.35,
                   help='act kind: cap on relative potential baseline reduction when near active subgoal')
    p.add_argument('--probe-holding', type=Path, default=DEFAULT_PROBES[0], help='holding probe (-fwd, act, rrst-fwd, and -recover)')
    p.add_argument('--probe-contact', type=Path, default=DEFAULT_PROBES[1], help='contact probe (rrst-fwd and -recover)')
    p.add_argument('--probe-count', type=Path, default=DEFAULT_COUNT_PROBE,
                   help='stack-count probe (count_probe.py) for rrst-fwd, -recover, and stage-aware selection')
    p.add_argument('--rrst-updater', type=Path, default=DEFAULT_RRST_UPDATER,
                   help='rrst-fwd: checkpoint path of trained RRSTUpdater (GRU_theta + Delta_theta)')
    p.add_argument('--rrst-decoder', type=Path, default=DEFAULT_RRST_DECODER,
                   help='rrst-fwd: optional LatentRGBDecoder checkpoint for decoding modified subgoals in videos')
    p.add_argument('--rrst-alpha', type=float, default=1.0,
                   help='rrst-fwd: scale factor on predicted latent subgoal residual (1.0 = full RRST update)')
    p.add_argument('--recover-settle-steps', type=int, default=10,
                   help='-recover: consecutive empty/out-of-contact frames after H: 1->0 before verifying drop')
    p.add_argument('--recover-stall-steps', type=int, default=80,
                   help='-recover: empty/out-of-contact frames at unchanged subgoal before switching box')
    p.add_argument('--recover-place-steps', type=int, default=60,
                   help='-recover: max frames in policy_place before timeout recovery to next box')
    p.add_argument('--stage-drop', type=float, default=0.,
                   help='goal kinds: penalty, in gaps of the active subgoal, per unit of imagined stage loss (drop)')
    p.add_argument('--stage-gain', type=float, default=0.,
                   help='goal kinds: bonus, in gaps of the active subgoal, per unit of imagined stage progress')
    p.add_argument('--stage-gamma', type=float, default=1.,
                   help='per-block discount of the drop penalty (an imagined drop at block h weighs gamma^h)')
    p.add_argument('--stage-log', action='store_true',
                   help='load the stage probes and log stage diagnostics in select_trace even with zero weights')

    p.add_argument('--seed', type=int, nargs='+', default=[0], help='Sample seed(s)')
    p.add_argument('--episodes', type=int, default=100, help='Number of scenes')
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--split', default='val')
    p.add_argument('--target-count', type=int, default=4)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)

    p.add_argument('--save-latents', action='store_true',
                   help='Save per-frame latents + privileged labels (holding/contact/...) and events to '
                        'planning_eval/RUN/latents/scene_<seed>_s<sample_seed>.npz (probe training data)')
    p.add_argument('--videos', type=int, default=10, help='Number of episodes to record')
    p.add_argument('--engine', choices=('vec', 'proc'), default='vec',
                   help="vec: one GPU process plans all --envs episodes in shared, CUDA-graphed batches while "
                        "CPU worker processes run the physics (~7x faster). proc: the original engine, one "
                        "whole episode per --workers process (needed for df / nopt kinds and --save-latents). "
                        "The two differ in floating-point rounding only; compare runs of the same engine.")
    p.add_argument('--envs', type=int, default=16, help='vec engine: episodes run in parallel')
    p.add_argument('--oracle-goals', choices=('off', 'apply', 'log'), default='off',
                   help='Diagnostic, privileged (vec engine): every --oracle-every planning rounds, run the RRST '
                        'counterfactual oracle from the true simulator state. apply: replace the remaining '
                        'subgoals with the oracle\'s (upper bound of a perfect RRST); log: only record how far the '
                        "agent's subgoals are from them (test-time RRST error). See oracle_goals.py")
    p.add_argument('--oracle-every', type=int, default=16, help='--oracle-goals: planning rounds between queries')
    p.add_argument('--oracle-no-sync', action='store_true',
                   help="--oracle-goals apply: keep the agent's own active-subgoal index instead of moving it "
                        "to the oracle's current subgoal m*")
    p.add_argument('--no-compile', action='store_true', help='vec engine: run the networks eagerly')
    p.add_argument('--gpus', default='0', help='GPU ids (the vec engine uses the first one only)')
    p.add_argument('--workers', type=int, default=8, help='proc engine: worker processes')
    p.add_argument('--strict-det', action='store_true',
                   help="Also enable torch.use_deterministic_algorithms (slower; not needed for reproducibility)")

    args = p.parse_args()
    if is_goal_kind(args.kind) and not args.goals.exists():
        p.error(f'--goals path does not exist: {args.goals}')
    if args.engine == 'vec':
        base = parse_kind(args.kind)[0]
        if base not in BASE_GOAL_KINDS:
            p.error(f'--engine vec does not support --kind {args.kind}; use --engine proc')
        if args.save_latents:
            p.error('--save-latents needs --engine proc')
        if args.envs < 1:
            p.error('--envs must be >= 1')
    if args.oracle_goals != 'off':
        if args.engine != 'vec':
            p.error('--oracle-goals needs --engine vec')
        if parse_kind(args.kind) not in (('goal-fwd', False), ('rrst-fwd', False)):
            p.error('--oracle-goals supports --kind goal-fwd and rrst-fwd')
        if args.oracle_every < 1:
            p.error('--oracle-every must be >= 1')

    out_dir = PROJECT_ROOT / 'planning_eval' / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    def _rel(v):
        if isinstance(v, Path):
            try:
                return str(v.relative_to(PROJECT_ROOT))
            except ValueError:
                return str(v)
        return v

    run_config = {k: _rel(v) for k, v in vars(args).items()}
    run_config['commit'] = code_version()
    (out_dir / 'run_config.json').write_text(json.dumps(run_config, indent=2))

    from assignment.training.data.signals import scene_split
    seeds, s = [], args.start_seed
    while len(seeds) < args.episodes:
        if scene_split(s) == args.split:
            seeds.append(s)
        s += 1

    # Deterministic video selection based on seed list and episode count
    video_rng = np.random.RandomState((args.seed[0] * 10000 + args.episodes) % (2 ** 31))
    n_videos = min(args.videos, len(seeds))
    video_indices = set(video_rng.choice(len(seeds), n_videos, replace=False).tolist()) if n_videos > 0 else set()

    task = dict(target_count=args.target_count, horizon=args.horizon, terminate_on_ground=False)
    agent_config = build_agent_config(args)
    wm = str(args.world_model) if args.world_model else None
    goals_path = str(args.goals) if is_goal_kind(args.kind) else None

    if args.strict_det:  # inherited by the spawned workers
        os.environ['EVAL_STRICT_DET'] = '1'
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    ctx = mp.get_context('spawn')
    gpus = [int(g) for g in args.gpus.split(',')]
    multi_seed = len(args.seed) > 1
    target = args.target_count

    per_seed_results = {}
    interrupted = True  # cleared only if every episode finishes; any exception saves as partial
    futures = []

    # Closing the terminal sends SIGHUP and `kill` sends SIGTERM; both would otherwise end the process
    # without running `finally`. Treat them like Ctrl-C so the partial results get written.
    def _stop(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, _stop)

    pool = runner = None
    if args.engine == 'proc':
        pool = ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                                   initargs=(ctx.Value('i', 0), gpus))

        def run_jobs(jobs):
            futures[:] = [pool.submit(run_episode, job) for job in jobs]
            index = {f: i for i, f in enumerate(futures)}
            for future in as_completed(futures):
                yield index[future], future.result()
    else:
        if len(gpus) > 1:
            print(f'--engine vec uses one GPU: {gpus[0]} (ignoring {gpus[1:]})', flush=True)
        oracle = None
        if args.oracle_goals != 'off':
            from assignment.training.planning.oracle_goals import load_or_build_refs
            oracle = dict(refs=str(load_or_build_refs(args.goals, seeds, workers=args.envs)),
                          mode=args.oracle_goals, every=args.oracle_every, sync_index=not args.oracle_no_sync)
        runner = VecRunner(args.kind, str(args.checkpoint), wm, agent_config, args.envs, gpus[0], task,
                           args.resolution, goals_path, compile=not args.no_compile, ctx=ctx, oracle=oracle)
        run_jobs = runner.run
    try:
        for si, sample_seed in enumerate(args.seed):
            video_dir = out_dir / 'video'
            record_video = (si == 0)
            jobs = [(args.kind, str(args.checkpoint), wm, agent_config, s, task, args.resolution,
                     str(video_dir / f'scene_{s}.mp4') if (record_video and i in video_indices) else None,
                     goals_path, sample_seed,
                     str(out_dir / 'latents' / f'scene_{s}_s{sample_seed}.npz') if args.save_latents else None)
                    for i, s in enumerate(seeds)]

            results = [None] * len(jobs)
            per_seed_results[sample_seed] = results  # filled in place, so every checkpoint sees it
            placed_so_far, grasp_so_far, done = [], 0, 0
            total = len(jobs)
            t0 = time.time()

            if multi_seed:
                print(f'\n--- seed {sample_seed} ---', flush=True)

            for i, r in run_jobs(jobs):
                results[i] = r
                # Checkpoint every episode the moment it finishes (atomic write).
                save_outputs(out_dir, per_seed_results, target, args.kind, agent_config, seeds, task,
                             status='running')
                # Print in submission order so logs of two runs line up line by line.
                while done < total and results[done] is not None:
                    r = results[done]
                    done += 1
                    placed_so_far.append(r['max_placed'])
                    grasp_so_far += (r['grasp_steps'] > 0)

                    ge1 = sum(p >= 1 for p in placed_so_far) / done
                    ge2 = sum(p >= 2 for p in placed_so_far) / done
                    ge3 = sum(p >= 3 for p in placed_so_far) / done
                    eq4 = sum(p >= target for p in placed_so_far) / done
                    grasp = grasp_so_far / done
                    mean = sum(placed_so_far) / done

                    finished = sum(x is not None for x in results)
                    elapsed = time.time() - t0
                    eta = elapsed / finished * (total - finished)

                    print(f'[{done:>{len(str(total))}}/{total}] '
                          f'scene={r["scene_seed"]}  placed={r["max_placed"]}  '
                          f'>=1 {ge1:.3f}  >=2 {ge2:.3f}  >=3 {ge3:.3f}  4 {eq4:.3f}  '
                          f'G {grasp:.3f}  mean {mean:.2f}±{mean_se(placed_so_far)[1]:.2f}  '
                          f'ETA {fmt_eta(eta)}', flush=True)
                    ev = total_events(results[:done])
                    print('    events so far: ' + '  '.join(f'{k}={v}' for k, v in ev.items()), flush=True)

            wall_s = round(time.time() - t0, 1)
            summ = summarize(results, target)

            print(f'seed={sample_seed} done  '
                  f'>=1={summ["reached"]["placed>=1"]:.3f}  '
                  f'>=2={summ["reached"]["placed>=2"]:.3f}  '
                  f'>=3={summ["reached"]["placed>=3"]:.3f}  '
                  f'4={summ["reached"][f"placed>={target}"]:.3f}  '
                  f'Grasp={summ["grasped"]:.3f}  '
                  f'mean_box={summ["mean_max_placed"]:.3f}±{summ["mean_max_placed_se"]:.3f}  '
                  f'95%CI=[{summ["mean_max_placed_ci95"][0]:.2f}, {summ["mean_max_placed_ci95"][1]:.2f}]  '
                  f'wall={wall_s}s', flush=True)
            print('    events total: ' + '  '.join(f'{k}={v}' for k, v in summ['event_totals'].items()),
                  flush=True)
        interrupted = False

    except KeyboardInterrupt:
        for f in futures:
            f.cancel()
        if pool is not None:
            _kill_workers(pool)

    finally:
        for sig in (signal.SIGHUP, signal.SIGTERM):  # a second signal must not abort the final save
            signal.signal(sig, signal.SIG_IGN)
        save_outputs(out_dir, per_seed_results, target, args.kind, agent_config, seeds, task, interrupted)
        if pool is not None:
            if interrupted:
                _kill_workers(pool)  # also covers non-KeyboardInterrupt errors
            pool.shutdown(wait=not interrupted, cancel_futures=True)
        if runner is not None:
            runner.close(kill=interrupted)
        n = sum(r is not None for rs in per_seed_results.values() for r in rs)
        try:  # stdout is gone if the terminal was closed
            tag = f' (PARTIAL: {n} episodes)' if interrupted else ''
            print(f'\nResults{tag} saved to {out_dir}', flush=True)
        except OSError:
            pass


if __name__ == '__main__':
    main()
