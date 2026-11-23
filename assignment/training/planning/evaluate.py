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
BASE_GOAL_KINDS = ('goal', 'goal-fwd', 'dps', 'dps-fwd', 'nopt', 'nopt-fwd')
RECOVER_BASES = ('goal', 'goal-fwd', 'dps', 'dps-fwd')  # TODO: nopt / nopt-fwd recovery variants
KINDS = ('df',) + BASE_GOAL_KINDS + tuple(f'{b}-recover' for b in RECOVER_BASES)
DEFAULT_PROBES = (PROJECT_ROOT / 'checkpoints/probe/holding-mlp-c1.pt',
                  PROJECT_ROOT / 'checkpoints/probe/contact-mlp-c1.pt')
DEFAULT_GOAL_LABELS = PROJECT_ROOT / 'checkpoints/stack-baseline/goal-labels-every80.npz'
SWITCH_TYPES = ('advance', 'advance_blocked', 'catch_up', 'segment_end_lost', 'segment_end_released', 'policy_on')


def parse_kind(kind):
    """'dps-fwd-recover' -> ('dps-fwd', True); 'goal' -> ('goal', False)."""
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
        from assignment.training.planning.agent import (
            DPSGoalAgent, GoalPlanningAgent, LatentPolicyAgent, NoiseOptGoalAgent,
        )
        base, recover = parse_kind(kind)
        if recover and base not in RECOVER_BASES:
            raise NotImplementedError(f'failure recovery is not supported for {base} yet')  # TODO
        kwargs = dict(config)
        if world_model:
            kwargs.setdefault('world_model', world_model)
        if base == 'df':
            _worker[key] = LatentPolicyAgent(checkpoint, 'cuda', **kwargs)
        else:
            kwargs['scoring'] = 'forward' if base.endswith('-fwd') else 'endpoint'
            kwargs.pop('goal_labels', None)  # read by run_episode, not an agent argument
            if recover:
                kwargs['recover'] = True
            cls = {'goal': GoalPlanningAgent, 'dps': DPSGoalAgent, 'nopt': NoiseOptGoalAgent}.get(base.split('-')[0])
            if cls is None:
                raise ValueError(kind)
            _worker[key] = cls(checkpoint, 'cuda', **kwargs)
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
    ('segment_end', (220, 40, 40), None),   # label set from the reason (LOST / RELEASED)
    ('catch_up', (40, 110, 230), 'CATCH-UP'),
    ('advance_blocked', (240, 210, 30), 'BLOCKED'),
)


def goal_panel(agent, goal_frames):
    """Active subgoal image annotated with 'm=<index>/<last>' and, for -recover planners, the subgoal
    type, the current hand state H/C and the latest recovery event (coloured border)."""
    from PIL import Image, ImageDraw
    panel = goal_frames[min(agent.index, len(goal_frames) - 1)].copy()
    color, label = None, ''
    if getattr(agent, 'recover', False):
        label = f'{agent.types[agent.index].upper()} H{int(bool(agent.H))}C{int(bool(agent.C))}'
        if agent.mode == 'exhausted':
            color, label = (150, 60, 200), 'DONE (policy)'
            panel = (panel * .45).astype(np.uint8)
        else:
            for ev, col, lab in EVENT_STYLE:
                k = agent.last_event.get(ev)
                if k is not None and agent.calls - 1 - k < FLASH:
                    if ev == 'segment_end':
                        last = next(e for e in reversed(agent.goal_events) if e['type'] == 'segment_end')
                        lab = 'LOST' if last['reason'] == 'lost' else 'RELEASED'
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


def run_episode(job):
    kind, checkpoint, world_model, config, seed, task_kwargs, resolution, video, goals, sample_seed, latents = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import events, row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from cube_pick.env import DT
    import hashlib
    import random as _random
    import torch
    import mujoco

    episode_seed = seed + 1_000_000 * sample_seed
    # Seed ALL global RNGs so any library code that touches them is deterministic
    np.random.seed(int(episode_seed) % (2**32))
    _random.seed(int(episode_seed))
    torch.manual_seed(int(episode_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(episode_seed))

    agent = make_agent(kind, checkpoint, world_model, config)
    goal_frames = None
    if is_goal_kind(kind):
        goal_frames, init_frame = scene_goal_frames(goals, seed)
        oracle = parse_kind(kind)[1] and config.get('recover_labels') == 'oracle'
        agent.reset(goal_frames, init_frame, episode_seed,
                    **({'goal_labels': scene_goal_labels(config['goal_labels'], seed)} if oracle else {}))
    else:
        agent.reset(episode_seed)
    task = TaskConfig(**task_kwargs)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = resolution
    # Running digest of (physics state, frame, action) at every replanning step (diagnostic: two
    # episodes followed the same trajectory iff their traces match).
    trace = hashlib.md5()
    state_buf = np.empty(mujoco.mj_stateSize(env.env.model, mujoco.mjtState.mjSTATE_INTEGRATION))
    max_placed, first_placement, ground, info, success = 0, None, 0, {}, False
    touched = lifted = 0
    stage_steps = []
    # Full privileged object trajectory for the offline event labeler (env.history keeps only 31 rows).
    obj_rows = [{k: v for k, v in env.env.history[-1].items() if k.startswith('object_')}]
    frames, start, agent_s = [], time.time(), 0.
    lat = defaultdict(list)  # per-frame latents + privileged labels (--save-latents)
    oracle = goal_frames is not None and parse_kind(kind)[1] and config.get('recover_labels') == 'oracle'
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            t0 = time.time()
            block = agent.step(frame, truth=hand_state(env.env.history[-1], env.members)) if oracle \
                else agent.step(frame)
            agent_s += time.time() - t0
            if latents:
                log_frame(lat, step, agent.last_z, env.env.history[-1], env.members)
            mujoco.mj_getState(env.env.model, env.env.data, state_buf, mujoco.mjtState.mjSTATE_INTEGRATION)
            trace.update(state_buf.tobytes())
            trace.update(frame.tobytes())
            trace.update(np.ascontiguousarray(block).tobytes())
            if video:
                frames.append(frame if goal_frames is None else
                              np.concatenate([frame, goal_panel(agent, goal_frames)], axis=0))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step + 1)
        ground += info['ground']
        row = env.env.history[-1]
        obj_rows.append({k: v for k, v in row.items() if k.startswith('object_')})
        touched += bool((row_hand_parts(row)[0] >= 2).any())
        lifted += bool((row_lifted(row) & ~env.members).any())
        if info['placed'] > max_placed and first_placement is None:
            first_placement = step + 1
        max_placed = max(max_placed, info['placed'])
        if terminated or truncated:
            success = bool(info['success'])
            break
    truth = {k: np.stack([r[k] for r in obj_rows]) for k in obj_rows[0]}
    found = events(truth, env.goal, env.half)
    env.close()
    if latents:
        save_latents(latents, lat, found, kind, seed, sample_seed,
                     agent.goals if goal_frames is not None else None)
    if video:
        from assignment.training.data.recording import write_video
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        write_video(Path(video), [f[None] for f in frames], STRIDE)
    goal_info = {}
    if is_goal_kind(kind):
        goal_info = dict(goal_index=agent.index, goals=len(goal_frames),
                         plan_trace=[list(t) for t in agent.trace],
                         plan_stats=plan_stats(agent.trace, found, step + 1),
                         goal_events=[{'step': e['step'], 'video_frame': e['step'] // STRIDE,
                                       'video_time': round(e['step'] * DT, 1),
                                       **{k: v for k, v in e.items() if k != 'step'}}
                                      for e in agent.goal_events],
                         # [step, m, real_m, r_prev, r_m, r_next, r1_m, tstar_m], see agent._log_reach
                         reach_trace=agent.reach_trace)
        sw = Counter(e['type'] + (f"_{e['reason']}" if e['type'] == 'segment_end' else '')
                     for e in agent.goal_events)
        goal_info['plan_stats']['switches'] = {t: int(sw[t]) for t in SWITCH_TYPES}
        if getattr(agent, 'recover', False):
            goal_info.update(
                goal_types=agent.types,
                goal_segments=[{k: v for k, v in sg.items()} for sg in agent.segs],
                goal_label_probs=agent.goal_label_probs,
                # [step, m, type of g_m, H, C, p_hold, p_contact] per agent frame (after the update)
                recover_trace=agent.recover_trace)
    return dict(scene_seed=seed, sample_seed=sample_seed, success=success, steps=step + 1, max_placed=int(max_placed), **goal_info,
                final_count=int(info.get('count', 0)), first_placement_step=first_placement,
                ground_falls=int(ground), grasp_steps=int(touched), lifted_steps=int(lifted),
                stage_steps=stage_steps, event_counts=event_counts(found),
                events=[dict(step=int(e['step']), event=e['event'], object=int(e['object'])) for e in found],
                trace=trace.hexdigest(), agent_s=round(agent_s, 1), seconds=round(time.time() - start, 1))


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
        config['recover_labels'] = args.recover_labels
        if args.recover_labels == 'probe':
            config['probe_holding'] = str(args.probe_holding)
            config['probe_contact'] = str(args.probe_contact)
        else:
            config['goal_labels'] = str(args.goal_labels)
    if base in ('dps', 'dps-fwd'):
        config['guide_alpha'] = args.guide_alpha
        config['guide_start'] = args.guide_start
    if base in ('nopt', 'nopt-fwd'):
        config['opt_steps'] = args.opt_steps
        config['opt_lr'] = args.opt_lr
        config['opt_lam'] = args.opt_lam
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
                   help='Planner; a -recover suffix adds box-loss recovery driven by hand-state labels')
    p.add_argument('--candidates', type=int, default=16, help='Candidate chunks per replanning step (goal kinds)')
    p.add_argument('--execute', type=int, default=1, help='Blocks to execute per replanning step')
    p.add_argument('--generate', type=int, default=None, help='Blocks to generate per candidate (default: policy horizon)')
    p.add_argument('--n-steps', type=int, default=10, help='Diffusion sampling steps')
    p.add_argument('--tau', type=float, default=0.25, help='Goal advancement threshold (goal kinds)')
    p.add_argument('--recover-labels', choices=('probe', 'oracle'), default='probe',
                   help='-recover kinds: hand-state labels from the latent probes, or simulator ground truth '
                        '(subgoals from --goal-labels, current state from the simulator)')
    p.add_argument('--probe-holding', type=Path, default=DEFAULT_PROBES[0], help='holding probe (-recover, probe labels)')
    p.add_argument('--probe-contact', type=Path, default=DEFAULT_PROBES[1], help='contact probe (-recover, probe labels)')
    p.add_argument('--goal-labels', type=Path, default=DEFAULT_GOAL_LABELS,
                   help='subgoal ground truth from goal_labels.py (-recover, oracle labels)')
    p.add_argument('--guide-alpha', type=float, default=0.1, help='DPS guidance strength (dps kind)')
    p.add_argument('--guide-start', type=float, default=0.5, help='DPS: only guide when t <= this (dps kind)')
    p.add_argument('--opt-steps', type=int, default=5, help='Noise-opt: Adam iterations (nopt kind)')
    p.add_argument('--opt-lr', type=float, default=0.01, help='Noise-opt: Adam learning rate (nopt kind)')
    p.add_argument('--opt-lam', type=float, default=0.01, help='Noise-opt: L2 regularisation weight (nopt kind)')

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
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--strict-det', action='store_true',
                   help="Also enable torch.use_deterministic_algorithms (slower; not needed for reproducibility)")

    args = p.parse_args()
    if is_goal_kind(args.kind) and not args.goals.exists():
        p.error(f'--goals path does not exist: {args.goals}')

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

    pool = ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                               initargs=(ctx.Value('i', 0), gpus))
    try:
        for si, sample_seed in enumerate(args.seed):
            video_dir = out_dir / 'video'
            record_video = (si == 0)
            jobs = [(args.kind, str(args.checkpoint), wm, agent_config, s, task, args.resolution,
                     str(video_dir / f'scene_{s}.mp4') if (record_video and i in video_indices) else None,
                     goals_path, sample_seed,
                     str(out_dir / 'latents' / f'scene_{s}_s{sample_seed}.npz') if args.save_latents else None)
                    for i, s in enumerate(seeds)]

            futures = [pool.submit(run_episode, job) for job in jobs]
            index = {f: i for i, f in enumerate(futures)}
            results = [None] * len(jobs)
            per_seed_results[sample_seed] = results  # filled in place, so every checkpoint sees it
            placed_so_far, grasp_so_far, done = [], 0, 0
            total = len(jobs)
            t0 = time.time()

            if multi_seed:
                print(f'\n--- seed {sample_seed} ---', flush=True)

            for future in as_completed(futures):
                results[index[future]] = future.result()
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
        _kill_workers(pool)

    finally:
        for sig in (signal.SIGHUP, signal.SIGTERM):  # a second signal must not abort the final save
            signal.signal(sig, signal.SIG_IGN)
        save_outputs(out_dir, per_seed_results, target, args.kind, agent_config, seeds, task, interrupted)
        if interrupted:
            _kill_workers(pool)  # also covers non-KeyboardInterrupt errors
        pool.shutdown(wait=not interrupted, cancel_futures=True)
        n = sum(r is not None for rs in per_seed_results.values() for r in rs)
        try:  # stdout is gone if the terminal was closed
            tag = f' (PARTIAL: {n} episodes)' if interrupted else ''
            print(f'\nResults{tag} saved to {out_dir}', flush=True)
        except OSError:
            pass


if __name__ == '__main__':
    main()
