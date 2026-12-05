"""Stage 5. Closed-loop evaluation of the latent policy and goal-conditioned planners.

Every STRIDE=5 control steps, the front and side wrist cameras are rendered at 128 px
with EGL, tiled horizontally into a (128, 256, 3) frame, and passed to the agent, which
returns the next 5 raw actions. Each --configs entry is a JSON object of agent keyword
arguments; every (checkpoint, config, sample_seed) tuple writes its own JSON report.

Engines:
  vec   (default, planners) one GPU process plans --envs concurrent episodes in shared, CUDA-graphed
        batches (planning/vec.py) while --envs CPU worker processes step and render the simulators.
  proc  one whole episode per worker process (--workers); needed for --kind df.
Both produce the same report format; results agree statistically, not bit for bit.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np

_worker = {}
_goals = {}


def event_counts(found):
    """Count of every signals.EVENTS type (zeros included) in one episode's event list."""
    from assignment.training.data.signals import EVENTS
    c = Counter(e['event'] for e in found)
    return {k: int(c[k]) for k in EVENTS}


def total_events(results):
    from assignment.training.data.signals import EVENTS
    return {k: int(sum(r['event_counts'][k] for r in results if 'event_counts' in r)) for k in EVENTS}


def summarize(results, target):
    from assignment.training.planning.compare import mean_se, t_ci
    n = len(results)
    hist = Counter(min(r['max_placed'], target) for r in results)
    placed, final = [r['max_placed'] for r in results], [r['final_count'] for r in results]
    out = dict(
        episodes=n,
        success=sum(r['success'] for r in results)/n,
        reached={f'placed>={k}': sum(r['max_placed'] >= k for r in results)/n for k in range(1, target+1)},
        max_placed_hist={str(k): hist[k] for k in sorted(hist)},
        grasped=sum(r['grasp_steps'] > 0 for r in results)/n,
        lifted=sum(r['lifted_steps'] >= 5 for r in results)/n,
        mean_max_placed=float(np.mean(placed)),
        mean_max_placed_se=mean_se(placed)[1],
        mean_max_placed_ci95=list(t_ci(placed, .95)),
        mean_final_placed=float(np.mean(final)),
        mean_final_placed_se=mean_se(final)[1],
        mean_steps_success=(float(np.mean([r['steps'] for r in results if r['success']]))
                            if any(r['success'] for r in results) else None),
        ground_fall_episodes=sum(r['ground_falls'] > 0 for r in results)/n,
        event_totals=total_events(results))
    keyframe = [r for r in results if 'warning_frac' in r]
    if keyframe:
        out['keyframe'] = dict(
            any_warning_frac=float(np.mean([r['any_warning_frac'] for r in keyframe])),
            warning_frac={w: float(np.mean([r['warning_frac'][w] for r in keyframe])) for w in WARNINGS},
            flicker_blocks_per_episode=float(np.mean([r['flicker_blocks'] for r in keyframe])),
            mean_confidence=float(np.mean([r['mean_confidence'] for r in keyframe])))
    return out


def _write_atomic(path, text):
    """Write via a temp file + rename so a kill mid-write never leaves a truncated file."""
    tmp = path.with_name(path.name+'.tmp')
    with open(tmp, 'w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def result_text(per_seed, target, status):
    """result.txt: one row per sample seed (+ 'all'), as in earlier planning_eval runs."""
    from assignment.training.data.signals import EVENTS
    short = dict(grasp_attempt='attempt', grasp_failure='g_fail', placement='place', ground_fall='gnd_fall')
    names = [short.get(k, k) for k in EVENTS]
    header = (f'{"seed":>6}  {"episodes":>8}  {">=1":>6}  {">=2":>6}  {">=3":>6}  {"4":>6}  {"Grasp":>6}  {"success":>7}  '
              f'{"mean_box":>8}  {"±SE":>6}  {"95% CI":>14}  {"final_box":>9}'+''.join(f'  {m:>8}' for m in names))
    sep = '-'*len(header)

    def line(name, summ):
        r, (lo, hi), ev = summ['reached'], summ['mean_max_placed_ci95'], summ['event_totals']
        return (f'{name:>6}  {summ["episodes"]:>8}  {r["placed>=1"]:>6.3f}  {r["placed>=2"]:>6.3f}  {r["placed>=3"]:>6.3f}  '
                f'{r[f"placed>={target}"]:>6.3f}  {summ["grasped"]:>6.3f}  {summ["success"]:>7.3f}  '
                f'{summ["mean_max_placed"]:>8.3f}  {summ["mean_max_placed_se"]:>6.3f}  [{lo:5.2f}, {hi:5.2f}]  '
                f'{summ["mean_final_placed"]:>9.3f}'+''.join(f'  {ev[k]:>8d}' for k in EVENTS)+'\n')
    done = [r for rs in per_seed.values() for r in rs if r is not None]
    text = ''
    if status != 'complete':
        text += f'# PARTIAL ({"still running" if status == "running" else status}: {len(done)} episodes finished)\n'
    text += header+'\n'+sep+'\n'
    for ss, rs in per_seed.items():
        rs = [r for r in rs if r is not None]
        if rs:
            text += line(ss, summarize(rs, target))
    overall = summarize(done, target)
    if len(per_seed) > 1:
        text += sep+'\n'+line('all', overall)
    if 'keyframe' in overall:
        k = overall['keyframe']
        text += ('\nKeyframe generator warnings (share of blocks): any={:.3f}  '.format(k['any_warning_frac'])
                 + '  '.join(f'{w}={v:.3f}' for w, v in k['warning_frac'].items())
                 + f"\n  type flips per episode={k['flicker_blocks_per_episode']:.2f}  mean confidence={k['mean_confidence']:.3f}\n")
    text += ('\nmean_box = mean max placed (±SE / 95% CI: t-interval of the mean); final_box = mean placed at the end.\n'
             'Two runs differ only if their difference is resolved: python -m assignment.training.planning.compare RUN_A RUN_B\n'
             'Event columns: cumulative signals.events() counts over all episodes of that row.\n')
    return text


def save_outputs(out_dir, per_seed, target, meta, status):
    """Rewrite report.json and result.txt from the episodes finished so far (atomic)."""
    done = [r for rs in per_seed.values() for r in rs if r is not None]
    if not done:
        return
    _write_atomic(out_dir/'result.txt', result_text(per_seed, target, status))
    seed_summaries = [summarize([r for r in rs if r is not None], target) for rs in per_seed.values()
                      if any(r is not None for r in rs)]
    report = dict(meta, status=status, interrupted=status == 'interrupted', completed_episodes=len(done),
                  summary=summarize(done, target), seed_summaries=seed_summaries, episodes=done)
    _write_atomic(out_dir/'report.json', json.dumps(report, indent=1))


def summary_lines(per_seed, target):
    """Printed at the end of a run: mean max placed, mean final placed, success, then >=1..4."""
    rows = [(str(ss), [r for r in rs if r is not None]) for ss, rs in per_seed.items()]
    if len(rows) > 1:
        rows.append(('all', [r for _, rs in rows for r in rs]))
    out = []
    for name, rs in rows:
        if not rs:
            continue
        sm = summarize(rs, target)
        lo, hi = sm['mean_max_placed_ci95']
        r = sm['reached']
        out.append(f'seed {name:>3} ({sm["episodes"]} episodes): mean max placed {sm["mean_max_placed"]:.3f} '
                   f'± {sm["mean_max_placed_se"]:.3f} [{lo:.2f}, {hi:.2f}]   mean final placed {sm["mean_final_placed"]:.3f}   '
                   f'success {sm["success"]:.3f}   >=1 {r["placed>=1"]:.3f}  >=2 {r["placed>=2"]:.3f}  '
                   f'>=3 {r["placed>=3"]:.3f}  4 {r[f"placed>={target}"]:.3f}')
    return out


def code_version():
    """Git commit of this checkout, with a -dirty suffix if tracked files are modified."""
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ('-dirty' if dirty else '')


def _die_with_parent():
    """Linux: have the kernel SIGKILL this worker as soon as the parent process dies (Ctrl-C, closed
    terminal, kill -9, crash), so no orphan keeps holding GPU memory or an EGL context."""
    try:
        import ctypes
        libc = ctypes.CDLL('libc.so.6', use_errno=True)
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        if os.getppid() == 1:
            os._exit(1)
    except OSError:
        pass


def init_worker(counter, gpus):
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


def make_agent(kind, checkpoint, world_model, config, extra=None):
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True), json.dumps(extra, sort_keys=True))
    if key not in _worker:
        _worker.clear()
        from assignment.training.planning.agent import (ForwardGoalAgent, GoalPlanningAgent, KeyframePlanningAgent,
                                                        LatentPolicyAgent)
        kwargs = dict(config)
        if world_model:
            kwargs.setdefault('world_model', world_model)
        if kind == 'df':
            _worker[key] = LatentPolicyAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'goal':
            _worker[key] = GoalPlanningAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'goal-fwd':
            _worker[key] = ForwardGoalAgent(checkpoint, 'cuda', probe_holding=extra['probe_holding'], **kwargs)
        elif kind == 'keyframe':
            _worker[key] = KeyframePlanningAgent(checkpoint, 'cuda', subgoal=extra['subgoal'], bank=extra.get('bank'),
                                                 readout=extra.get('readout'), decoder=extra.get('decoder'), **kwargs)
        else:
            raise ValueError(kind)
    return _worker[key]


def scene_goal_frames(path, seed):
    """The scene's subgoal sequence and its initial frame."""
    if _goals.get('path') != path:
        with np.load(path) as f:
            _goals.clear()
            _goals.update(path=path, data={k: f[k] for k in f.files})
            _goals['row'] = {s: i for i, s in enumerate(_goals['data']['seeds'].tolist())}
    d, i = _goals['data'], _goals['row'][seed]
    if 'sub_frames' not in d:
        raise ValueError(f"{path} has no dense subgoals; regenerate it with goals.py --every N")
    return d['sub_frames'][i, :d['sub_count'][i]], d['init_frames'][i]


GOAL_KINDS = ('goal', 'goal-fwd')   # planners that follow the fixed every-80 subgoal images
KIND_TEXT = dict(df='Policy only (no planning)', goal='Planner, fixed every-80 subgoals',
                 **{'goal-fwd': 'Planner (goal-fwd), fixed every-80 subgoals'},
                 keyframe='Planner, generated keyframe subgoals')
WARNING_TEXT = dict(unfamiliar_input='Unfamiliar scene: unlike any training frame',
                    implausible_goal='Subgoal unlike any real keyframe',
                    far_jump='Subgoal unusually far from the current state',
                    unsure_phase='Generator unsure which phase comes next',
                    flicker='Subgoal type flipping back and forth')


def ghost_state(env, ghost, held_now):
    """Scratch MjData: the current scene with the hand set to the subgoal's readout (and, if the
    readout says a box is held, that box moved to the readout position). Visualization only."""
    import mujoco
    data = mujoco.MjData(env.model)
    mujoco.mj_copyData(data, env.model, env.data)
    data.qpos[env.qids] = ghost['joints']
    if ghost['held'] > .5:
        if held_now:
            box = held_now[0]
        else:  # the box nearest (horizontally) to where the readout puts the held box
            pos = np.stack([data.qpos[q:q+3] for q in env.object_qids])
            box = int(np.argmin(np.linalg.norm(pos[:, :2]-ghost['box'][:2], axis=-1)))
        q = env.object_qids[box]
        data.qpos[q:q+3] = ghost['box']
    data.qvel[:] = 0
    mujoco.mj_forward(env.model, data)
    return data


def type_strip(width, height, history, horizon, now):
    """Generated subgoal type per block as coloured bands; red marks over blocks with warnings."""
    from assignment.training.subgoal.playback import PALETTE
    strip = np.full((height, width, 3), 30, np.uint8)
    x = lambda t: min(width-1, int(t/max(1, horizon)*width))
    band = max(1, x(5))
    for step, type_id, warn in history:
        if type_id is not None:
            strip[height//3:, x(step):x(step)+band] = PALETTE[type_id]
        if warn:
            strip[:height//3, x(step):x(step)+band] = (230, 40, 40)
    strip[:, max(0, x(now)-1):x(now)+2] = 255
    return strip


def diag_frame(renderer, kind, env, step, placed, goal_frames, record, history, horizon, title):
    """Diagnostic video frame: camera views on the left (no text on them), text in a panel on the right.

    Keyframe planner: the SUBGOAL row re-renders *this* scene with the hand (and a held box) placed where
    the readout of the generated subgoal puts it, so nothing but the subgoal's physical content changes;
    a marker on the live view shows the subgoal's grasp point. The panel also shows the decoder's images
    of the current latent and of the subgoal (generic colours: the latent keeps little appearance)."""
    from PIL import Image
    from assignment.training.planning.diag import border, text_panel, title_bar
    from assignment.training.subgoal.playback import GENERIC_TEXT, LEGEND, PALETTE, PANEL_WIDTH, config_box_names
    size = renderer.size
    names = config_box_names(env.config)
    warnings = list(record.get('warnings') or [])+(['flicker'] if record.get('flicker') else [])
    held, touched = record.get('held') or [], record.get('touched') or []
    ghost = record.get('ghost')
    color = tuple(int(c) for c in PALETTE[record['type_id']]) if 'type_id' in record else (225, 225, 228)
    markers = [dict(pos=ghost['hand'], size=.012, rgba=(*[c/255 for c in color], .85))] if ghost else []
    live = renderer.render(markers=markers)
    if warnings:
        live = border(live, (220, 40, 40))
    blank = np.zeros((size, 2*size, 3), np.uint8)
    items = [('heading', 'EPISODE'), ('body', f'{KIND_TEXT[kind]}   ·   {title}'),
             ('heading', f'NOW   ·   t = {step*.1:.1f} s'),
             ('body', f'Tower: {placed} placed'),
             ('body', 'Holding: '+(', '.join(f'the {names[i]}' for i in held) if held else 'nothing')),
             ('muted', 'Touching: '+(', '.join(names[i] for i in touched) if touched else 'nothing'))]
    decoded = None
    if kind == 'keyframe' and 'type_id' in record:
        text = GENERIC_TEXT[record['type_id']]
        items += [('heading', 'GENERATED SUBGOAL', color), ('strong', text[0].upper()+text[1:], color),
                  ('muted', f"confidence {record['confidence']:.0%}   ·   expected in {record['tau']*.5:.1f} s")]
        if 'type2_id' in record:
            t2 = GENERIC_TEXT[record['type2_id']]
            items.append(('body', f"then: {t2}  (in {record['tau2']*.5:.1f} s)",
                          tuple(int(c) for c in PALETTE[record['type2_id']])))
        if ghost:
            items.append(('muted', f"readout of the subgoal: touching {ghost['touch']:.0%}  ·  holding {ghost['held']:.0%}"))
        items.append(('heading', 'WARNINGS'))
        items += [('alert', WARNING_TEXT[w]) for w in warnings] or [('body', 'none', (120, 210, 130))]
        if 'input_nn' in record and 'limits' in record:
            limits = record['limits']
            items.append(('muted', f"scene novelty {record['input_nn']:.3f} (limit {limits['unfamiliar_input']:.3f})  ·  "
                                   f"subgoal novelty {record['goal_nn']:.3f} (limit {limits['implausible_goal']:.3f})  ·  "
                                   f"jump {record['jump']:.2f} (limit {limits['far_jump']:.2f})"))
        if ghost:
            goal_view = renderer.render(data=ghost_state(env, ghost, held), markers=markers)
            goal_bar = title_bar(2*size, 24, 'SUBGOAL  —  this scene with the hand moved to the generated subgoal', color)
        else:
            goal_view, goal_bar = blank, title_bar(2*size, 24, 'SUBGOAL  —  (no readout: pass --readout to see it)')
        decoded = record.get('decoded')
    elif kind in GOAL_KINDS and goal_frames is not None:
        from assignment.training.planning.diag import upscale
        index = min(record.get('goal_index', 0), len(goal_frames)-1)
        goal_view = upscale(goal_frames[index], size, 2*size)
        goal_bar = title_bar(2*size, 24, f'SUBGOAL  —  fixed image {index+1} of {len(goal_frames)} (128 px, upscaled)')
        items += [('heading', 'SUBGOAL'), ('body', f'Image {index+1} of {len(goal_frames)}')]
    else:
        goal_view, goal_bar = blank, title_bar(2*size, 24, 'SUBGOAL  —  none (policy only)')
    if 'best' in record:
        unit = 'keyframe gaps' if kind == 'keyframe' else 'latent units'
        target = (f" (reaches subgoal {record['best_target']})" if record.get('best_target', 1) > 1 else '')
        items += [('heading', 'PLANNER (16 imagined candidates)'),
                  ('body', f"best score {record['best']:.3f} {unit} at imagined step {record.get('best_step', 16)} of 16"
                           + target),
                  ('muted', f"median candidate {record['median']:.3f}   ·   worst {record['worst']:.3f}")]
    strip = type_strip(2*size, 32, history, horizon, step)
    left = np.concatenate([title_bar(2*size, 24, 'NOW  —  front camera  |  side camera   (dot: subgoal grasp point)'
                                     if markers else 'NOW  —  front camera  |  side camera'),
                           live, goal_bar, goal_view, strip], axis=0)
    legend = text_panel(PANEL_WIDTH, 156, [
        ('heading', 'STRIP: subgoal type per block (red = warning)'),
        ('swatches', [(tuple(int(c) for c in PALETTE[i]), n) for i, n in enumerate(LEGEND)], 2)]) \
        if kind == 'keyframe' else text_panel(PANEL_WIDTH, 156, [])
    blocks = []
    if decoded is not None:
        half = PANEL_WIDTH//2
        pics = [np.asarray(Image.fromarray(im).resize((half, half//2))) for im in decoded]
        blocks = [title_bar(PANEL_WIDTH, 22, 'DECODER (generic colours):  now  |  subgoal', (158, 162, 175)),
                  np.concatenate(pics, axis=1)]
    used = sum(len(b) for b in blocks)
    panel = np.concatenate([text_panel(PANEL_WIDTH, left.shape[0]-len(legend)-used, items)]+blocks+[legend], axis=0)
    return np.concatenate([left, panel], axis=1)


class EpisodeEnv:
    """Environment side of one evaluation episode: physics, rendering, privileged bookkeeping and the
    diagnostic video. Holds no agent, so it can live in a CPU worker process (vec engine).

    observe() -> (frame, truth) at every block boundary; act(block, record) runs the block's STRIDE
    control steps (record = truth + agent.diag(), used for the video); result() closes the env,
    writes the video and returns the env-side fields of the episode record."""

    def __init__(self, kind, seed, sample_seed, task_kwargs, resolution, video=None, diag=None, goals=None):
        from assignment.training.data.task import StackTaskEnv, TaskConfig
        from assignment.training.planning.diag import DiagRenderer
        self.kind, self.seed, self.video, self.diag = kind, seed, video, diag or {}
        self.task = TaskConfig(**task_kwargs)
        self.env = StackTaskEnv(self.task, seed)
        self.env.reset(('init', seed))
        self.env.env.resolution = resolution
        if self.diag.get('msaa'):
            # Read when the GL context is created (renderers are created lazily, so this is before).
            # Default 4x MSAA with shadows is not bit-reproducible on NVIDIA EGL (+-1 pixel jitter that
            # the closed loop amplifies); 2x is. Training data and the course baseline used the default.
            self.env.env.model.vis.quality.offsamples = int(self.diag['msaa'])
        self.renderer = DiagRenderer(self.env.env, self.diag['size']) if video else None
        self.goal_frames = scene_goal_frames(goals, seed)[0] if video and kind in GOAL_KINDS else None
        # Full privileged object trajectory for the event labeler (env.history keeps only 31 rows).
        self.obj_rows = [{k: v for k, v in self.env.env.history[-1].items() if k.startswith('object_')}]
        self.sample_seed = sample_seed
        self.title = f'scene {seed}   ·   sample seed {sample_seed}'
        self.history = []
        # Frames stream straight to ffmpeg (holding them would cost ~1.2 GB per 384-px episode).
        self.stream = None
        if video:
            from assignment.training.data.cache import STRIDE
            from assignment.training.data.recording import VideoStream
            self.stream = VideoStream(video, 1 if self.diag.get('every_step') else STRIDE)
        self.max_placed, self.first_placement, self.ground, self.info, self.success = 0, None, 0, {}, False
        self.touched = self.lifted = 0
        self.stage_steps, self.step_i, self.done = [], 0, False
        self.start = time.time()

    def observe(self):
        from assignment.training.data.signals import hand_point, tower
        from assignment.training.planning.diag import truth
        env = self.env.env
        frame = np.concatenate(list(env.render()), axis=1)
        row = env.history[-1]
        members, _ = tower(row, self.env.goal, self.env.half)
        # Privileged positions for the block log (subgoal analysis); never seen by the agent.
        where = dict(hand=np.round(hand_point(env), 4).tolist(), boxes=np.round(row['object_bounds'].mean(1), 4).tolist(),
                     tower=[int(i) for i in np.flatnonzero(members)], goal_zone=np.round(self.env.goal, 4).tolist())
        return frame, dict(step=self.step_i, placed=int(self.info.get('placed', 0)), **truth(env), **where)

    def act(self, block, record=None):
        """Run one block (STRIDE control steps, fewer on termination). Returns done."""
        from assignment.training.data.cache import STRIDE
        from assignment.training.data.signals import row_hand_parts, row_lifted
        from assignment.training.planning.diag import truth
        env, record = self.env, record or {}
        if self.video:
            self.history.append((self.step_i, record.get('type_id'),
                                 bool(record.get('warnings') or record.get('flicker'))))
        for k in range(STRIDE):
            step = self.step_i
            if self.video and (k == 0 or self.diag.get('every_step')):
                live = record if k == 0 else dict(record, **truth(env.env))
                self.stream.append(diag_frame(self.renderer, self.kind, env.env, step, int(self.info.get('placed', 0)),
                                              self.goal_frames, live, self.history, self.task.horizon, self.title))
            _, _, terminated, truncated, self.info = env.step(block[k])
            info = self.info
            while len(self.stage_steps) < info['placed']:
                self.stage_steps.append(step+1)
            self.ground += info['ground']
            row = env.env.history[-1]
            self.obj_rows.append({k2: v for k2, v in row.items() if k2.startswith('object_')})
            self.touched += bool((row_hand_parts(row)[0] >= 2).any())
            self.lifted += bool((row_lifted(row) & ~env.members).any())
            if info['placed'] > self.max_placed and self.first_placement is None:
                self.first_placement = step+1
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
        from assignment.training.data.signals import events
        truth = {k: np.stack([r[k] for r in self.obj_rows]) for k in self.obj_rows[0]}
        found = events(truth, self.env.goal, self.env.half)
        if self.renderer is not None:
            self.renderer.close()
        self.env.close()
        if self.stream is not None:
            self.stream.close()
        return dict(scene_seed=self.seed, sample_seed=self.sample_seed, success=self.success, steps=self.step_i,
                    max_placed=int(self.max_placed), final_count=int(self.info.get('count', 0)),
                    first_placement_step=self.first_placement, ground_falls=int(self.ground),
                    grasp_steps=int(self.touched), lifted_steps=int(self.lifted), stage_steps=self.stage_steps,
                    event_counts=event_counts(found),
                    events=[dict(step=int(e['step']), event=e['event'], object=int(e['object'])) for e in found])


WARNINGS = ('unfamiliar_input', 'implausible_goal', 'far_jump', 'unsure_phase')


def reset_agent(agent, kind, goals, seed, episode_seed):
    if kind in GOAL_KINDS:
        goal_frames, init_frame = scene_goal_frames(goals, seed)
        agent.reset(goal_frames, init_frame, episode_seed)
        return len(goal_frames)
    if kind == 'keyframe':
        agent.reset(seed=episode_seed)
    else:
        agent.reset(episode_seed)
    return 0


def agent_fields(kind, agent, n_goals, blocks, block_log):
    """Agent-side fields of the episode record; also writes the per-block log."""
    if block_log:
        path = Path(block_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        drop = ('limits',)
        path.write_text(''.join(json.dumps({k: v for k, v in b.items() if k not in drop})+'\n' for b in blocks))
    if kind in GOAL_KINDS:
        out = dict(goal_index=agent.index, goals=n_goals)
        if kind == 'goal-fwd':
            out.update(switches=dict(agent.events))
        return out
    if kind == 'keyframe' and blocks:
        n = len(blocks)
        return dict(type_hist=dict(Counter(b['type'] for b in blocks)),
                    flicker_blocks=sum(bool(b.get('flicker')) for b in blocks),
                    warning_frac={w: sum(w in (b.get('warnings') or []) for b in blocks)/n for w in WARNINGS},
                    any_warning_frac=sum(bool(b.get('warnings')) for b in blocks)/n,
                    mean_confidence=float(np.mean([b['confidence'] for b in blocks])))
    return {}


def keep_records(kind, video, diag):
    return bool(video or diag['block_log'] or kind == 'keyframe')


def run_episode(job):
    """proc engine: one whole episode in this worker process."""
    kind, checkpoint, world_model, config, seed, task_kwargs, resolution, video, goals, sample_seed, diag, extra = job
    agent = make_agent(kind, checkpoint, world_model, config, extra)
    n_goals = reset_agent(agent, kind, goals, seed, seed+1_000_000*sample_seed)
    ep = EpisodeEnv(kind, seed, sample_seed, task_kwargs, resolution, video, diag, goals)
    keep, blocks, agent_s = keep_records(kind, video, diag), [], 0.
    while True:
        frame, obs = ep.observe()
        t0 = time.time()
        block = agent.step(frame)
        agent_s += time.time()-t0
        record = dict(obs, **agent.diag()) if keep else None
        if keep:
            blocks.append(record)
        if video and hasattr(agent, 'video_diag'):
            record = dict(record, **agent.video_diag())
        if ep.act(block, record):
            break
    fields = ep.result()
    return dict(fields, **agent_fields(kind, agent, n_goals, blocks, diag['block_log']), agent_s=round(agent_s, 1),
                seconds=round(time.time()-ep.start, 1))


def _env_worker(conn, gpu, task_kwargs, resolution):
    """vec engine: one CPU process running EpisodeEnv episodes on request (physics + EGL rendering)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _die_with_parent()
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    ep = None
    while True:
        msg = conn.recv()
        if msg[0] == 'reset':
            _, kind, seed, sample_seed, video, diag, goals = msg
            ep = EpisodeEnv(kind, seed, sample_seed, task_kwargs, resolution, video, diag, goals)
            conn.send(('obs',)+ep.observe())
        elif msg[0] == 'act':
            if ep.act(msg[1], msg[2]):
                conn.send(('done', ep.result()))
                ep = None
            else:
                conn.send(('obs',)+ep.observe())
        else:  # 'close'
            break


class VecRunner:
    """vec engine: plans n_envs concurrent episodes in shared GPU batches (planning/vec.py) in this
    process, while n_envs CPU worker processes (_env_worker) step and render their environments.

    Every round, each running episode contributes its current frame; frames are encoded in one batch,
    each agent observes (keyframe subgoals predicted in one batch), every agent that needs a chunk is
    planned in one batch, and each env executes its next block. A finished slot starts the next scene."""

    def __init__(self, kind, checkpoint, world_model, config, extra, n_envs, gpu, task, resolution, goals,
                 compile=True, ctx=None):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        from assignment.training.planning import vec
        self.vec, self.kind, self.goals, self.n = vec, kind, goals, n_envs
        template = make_agent(kind, checkpoint, world_model, config, extra)
        if not vec.supported(template):
            raise ValueError(f'--engine vec does not support {type(template).__name__}; use --engine proc')
        if compile:
            vec.compile_networks(template)
        self.agents = [template]+[template.clone() for _ in range(n_envs-1)]
        ctx = ctx or mp.get_context('spawn')
        self.conns, self.procs = [], []
        for _ in range(n_envs):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_env_worker, daemon=True, args=(child, gpu, task, resolution))
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)

    def _start(self, slot, i, job):
        kind, _, _, _, seed, _, _, video, goals, sample_seed, diag, _ = job
        n_goals = reset_agent(self.agents[slot], kind, goals, seed, seed+1_000_000*sample_seed)
        self.conns[slot].send(('reset', kind, seed, sample_seed, video, diag, goals))
        return dict(i=i, video=video, diag=diag, n_goals=n_goals, keep=keep_records(kind, video, diag), blocks=[],
                    agent_s=0., start=time.time())

    def _finish(self, slot, st, fields):
        extra = agent_fields(self.kind, self.agents[slot], st['n_goals'], st['blocks'], st['diag']['block_log'])
        return dict(fields, **extra, agent_s=round(st['agent_s'], 1), seconds=round(time.time()-st['start'], 1))

    def run(self, jobs):
        """Yields (job index, episode record) as episodes finish."""
        import torch
        pending = list(enumerate(jobs))[::-1]
        slots = {}
        for slot in range(self.n):
            if pending:
                slots[slot] = self._start(slot, *pending.pop())
        while slots:
            obs = {}
            for slot in list(slots):
                msg = self.conns[slot].recv()
                while msg[0] == 'done':
                    yield slots[slot]['i'], self._finish(slot, slots.pop(slot), msg[1])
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
            t0 = time.time()
            with torch.no_grad():
                zs = self.vec.encode_batch(agents, np.stack([obs[s][0] for s in order]), self.n)
                need = self.vec.observe_batch(agents, zs)
                chunks = dict(zip(need, self.vec.plan_batch([agents[k] for k in need], self.n))) if need else {}
                blocks = [a.act(chunks.get(k)) for k, a in enumerate(agents)]
            share = (time.time()-t0)/len(order)
            for k, s in enumerate(order):
                st = slots[s]
                st['agent_s'] += share
                record = None
                if st['keep']:
                    record = dict(obs[s][1], **agents[k].diag())
                    st['blocks'].append(record)
                if st['video'] and hasattr(agents[k], 'video_diag'):
                    record = dict(record, **agents[k].video_diag())
                self.conns[s].send(('act', blocks[k], record if st['video'] else None))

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


def fmt_eta(seconds):
    seconds = int(seconds)
    return f'{seconds//3600}h{seconds//60 % 60:02d}m' if seconds >= 3600 else f'{seconds//60}m{seconds % 60:02d}s'


def tag(config):
    return '_'.join(f'{k}{v}' for k, v in sorted(config.items())) or 'default'


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _rel(v):
    if isinstance(v, (list, tuple)):
        return [_rel(x) for x in v]
    if isinstance(v, Path):
        try:
            return str(v.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            return str(v)
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoints', nargs='+', type=Path)
    p.add_argument('--run-name', default=None, help='Write the run to planning_eval/RUN_NAME (or use --out-dir)')
    p.add_argument('--out-dir', type=Path, default=None,
                   help='Run directory: report.json, result.txt, run_config.json, video/ (and blocks/)')
    p.add_argument('--world-model', type=Path, default=None,
                   help="Optional world-model checkpoint path (overrides info['encoder'] in the policy checkpoint)")
    p.add_argument('--kind', choices=('df', 'goal', 'goal-fwd', 'keyframe'), default='df',
                   help='goal-fwd: the e9 planner (forward scoring + holding probe) on the every-80 subgoals')
    p.add_argument('--probe-holding', type=Path, default=Path('checkpoints/probe/holding-mlp-c1.pt'),
                   help='Holding probe for --kind goal-fwd')
    p.add_argument('--generator', type=Path, default=None, help='Keyframe generator checkpoint (--kind keyframe)')
    p.add_argument('--bank', type=Path, default=None,
                   help='Reference bank from subgoal.bank (default: bank.npz next to --generator, if present)')
    p.add_argument('--readout', type=Path, default=Path('checkpoints/keyframe/readout/readout.pt'),
                   help='Latent readout (subgoal.readout): ghost render of the subgoal in videos and the hold_weight '
                        'scoring term (skipped if missing)')
    p.add_argument('--decoder', type=Path, default=Path('checkpoints/rrst/decoder/model.pt'),
                   help='Latent->image decoder for videos (skipped if missing)')
    p.add_argument('--goals', type=Path, default=None, help='goals.npz from assignment.training.planning.goals (--kind goal)')
    p.add_argument('--configs', nargs='+', default=['{}'], help='JSON agent kwargs, e.g. {"generate": 16, "execute": 1}')
    p.add_argument('--split', default='val')
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--scenes', '--episodes', dest='scenes', type=int, default=100, help='Number of scenes')
    p.add_argument('--target-count', type=int, default=4)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--videos', type=int, default=10, help='Diagnostic videos for the first N scenes (first sample seed)')
    p.add_argument('--video-stride', type=int, default=1,
                   help='Record every k-th scene only (16 with --envs 16: about one recording worker at a time)')
    p.add_argument('--video-size', type=int, default=384,
                   help='Per-view pixel size of diagnostic videos (rendered separately from the agent input)')
    p.add_argument('--video-every-step', action='store_true',
                   help='Render diagnostic videos at every control step (10 Hz) instead of every block (2 Hz)')
    p.add_argument('--msaa', type=int, default=None,
                   help='Multisampling of the rendered frames (default: the model default, 4, as in the training data). '
                        '2 makes runs bit-reproducible; 4 has +-1 pixel EGL jitter between identical states')
    p.add_argument('--block-log', action='store_true',
                   help='Write per-block diagnostics (agent.diag() and privileged truth) as JSONL for every episode')
    p.add_argument('--sample-seeds', '--seed', dest='sample_seeds', type=int, nargs='+', default=[0],
                   help='Policy sampler seeds; each episode is seeded with scene_seed + 1e6 * sample_seed')
    p.add_argument('--engine', choices=('vec', 'proc'), default=None,
                   help='vec: one GPU process plans --envs episodes in shared CUDA-graphed batches (default for planners); '
                        'proc: one episode per worker process (default for --kind df)')
    p.add_argument('--envs', type=int, default=16, help='vec engine: episodes run in parallel')
    p.add_argument('--no-compile', action='store_true', help='vec engine: run the networks eagerly (no CUDA graphs)')
    p.add_argument('--gpus', default='0',
                   help='Comma-separated physical GPU ids (proc: workers round-robin; vec: the first one)')
    p.add_argument('--workers', type=int, default=8, help='proc engine: worker processes')
    args = p.parse_args()
    engine = args.engine or ('proc' if args.kind == 'df' else 'vec')
    if not args.out_dir and not args.run_name:
        p.error('give --run-name NAME (-> planning_eval/NAME) or --out-dir DIR')
    if args.kind in GOAL_KINDS and args.goals is None:
        p.error(f'--kind {args.kind} requires --goals')
    if engine == 'vec' and args.kind == 'df':
        p.error('--engine vec supports the planners (--kind goal/keyframe); use --engine proc for --kind df')
    extra = None
    if args.kind == 'goal-fwd':
        extra = dict(probe_holding=str(args.probe_holding))
    if args.kind == 'keyframe':
        if args.generator is None:
            p.error('--kind keyframe requires --generator')
        bank = args.bank or (args.generator.parent/'bank.npz')
        extra = dict(subgoal=str(args.generator), bank=str(bank) if bank.exists() else None,
                     readout=str(args.readout) if args.readout and args.readout.exists() else None,
                     decoder=str(args.decoder) if args.videos and args.decoder and args.decoder.exists() else None)
    from assignment.training.data.signals import scene_split
    seeds, seed = [], args.start_seed
    while len(seeds) < args.scenes:
        if scene_split(seed) == args.split:
            seeds.append(seed)
        seed += 1
    task = dict(target_count=args.target_count, horizon=args.horizon, terminate_on_ground=False)
    target = args.target_count
    ctx = mp.get_context('spawn')
    gpus = [int(g) for g in args.gpus.split(',')]
    wm = str(args.world_model) if args.world_model else None
    base = args.out_dir or PROJECT_ROOT/'planning_eval'/args.run_name
    several = len(args.checkpoints)*len(args.configs) > 1
    commit = code_version()

    # Closing the terminal (SIGHUP) or `kill` (SIGTERM) would skip `finally`; treat them like Ctrl-C.
    def _stop(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, _stop)
    pool = ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                               initargs=(ctx.Value('i', 0), gpus)) if engine == 'proc' else None
    runner = out = per_seed = meta = None
    try:
        for checkpoint in args.checkpoints:
            for config in map(json.loads, args.configs):
                out = base/f'{checkpoint.stem}.{tag(config)}' if several else base
                out.mkdir(parents=True, exist_ok=True)
                run_config = {k: _rel(v) for k, v in vars(args).items()}
                run_config.update(checkpoint=_rel(checkpoint), config=config, engine=engine, commit=commit,
                                  scene_seeds=[seeds[0], seeds[-1]], extra=extra)
                _write_atomic(out/'run_config.json', json.dumps(run_config, indent=2))
                meta = dict(commit=commit, kind=args.kind, engine=engine, policy=str(checkpoint), world_model=wm,
                            config=config, generator=extra and extra.get('subgoal'), bank=extra and extra.get('bank'),
                            goals=args.goals and str(args.goals), seeds=[seeds[0], seeds[-1]], task=task)
                per_seed = {ss: [None]*len(seeds) for ss in args.sample_seeds}
                if engine == 'vec':
                    if runner is not None:
                        runner.close()
                    t0 = time.time()
                    runner = VecRunner(args.kind, str(checkpoint), wm, config, extra, args.envs, gpus[0], task,
                                       args.resolution, args.goals and str(args.goals), compile=not args.no_compile,
                                       ctx=ctx)
                    print(json.dumps(dict(stage='vec_ready', run=str(out), envs=args.envs,
                                          compiled=not args.no_compile, seconds=round(time.time()-t0, 1))), flush=True)
                t_run = time.time()
                for si, sample_seed in enumerate(args.sample_seeds):
                    jobs = [(args.kind, str(checkpoint), wm, config, s, task, args.resolution,
                             str(out/'video'/f'scene_{s}.mp4')
                             if si == 0 and i % args.video_stride == 0 and i//args.video_stride < args.videos else None,
                             args.goals and str(args.goals), sample_seed,
                             dict(size=args.video_size, every_step=args.video_every_step, msaa=args.msaa,
                                  block_log=str(out/'blocks'/f'scene_{s}_seed{sample_seed}.jsonl')
                                  if args.block_log else None),
                             extra)
                            for i, s in enumerate(seeds)]
                    if len(args.sample_seeds) > 1:
                        print(f'\n--- sample seed {sample_seed} ---', flush=True)
                    if engine == 'vec':
                        stream = runner.run(jobs)
                    else:
                        from concurrent.futures import as_completed
                        futures = [pool.submit(run_episode, job) for job in jobs]
                        index = {f: i for i, f in enumerate(futures)}
                        stream = ((index[f], f.result()) for f in as_completed(futures))
                    t0, results = time.time(), per_seed[sample_seed]
                    for done, (i, r) in enumerate(stream, 1):
                        results[i] = r
                        save_outputs(out, per_seed, target, meta, 'running')
                        placed = [x['max_placed'] for x in results if x is not None]
                        rate = lambda k: sum(x >= k for x in placed)/done
                        eta = (time.time()-t0)/done*(len(jobs)-done)
                        print(f'[{done:>{len(str(len(jobs)))}}/{len(jobs)}] seed {sample_seed} scene {r["scene_seed"]} '
                              f'placed {r["max_placed"]} (final {r["final_count"]})   >=1 {rate(1):.3f}  >=2 {rate(2):.3f}  '
                              f'>=3 {rate(3):.3f}  4 {rate(target):.3f}  mean {np.mean(placed):.2f}   ETA {fmt_eta(eta)}',
                              flush=True)
                save_outputs(out, per_seed, target, meta, 'complete')
                print(f'\n=== {out}  ({fmt_eta(time.time()-t_run)})', flush=True)
                for line in summary_lines(per_seed, target):
                    print(line, flush=True)
                print(f'(table with event counts: {out/"result.txt"})', flush=True)
                per_seed = None
    except KeyboardInterrupt:
        if per_seed is not None:
            save_outputs(out, per_seed, target, meta, 'interrupted')
            print(f'interrupted: partial results saved to {out}', flush=True)
        if runner is not None:
            runner.close(kill=True)
            runner = None
        if pool is not None:
            for proc in list(getattr(pool, '_processes', {}).values()):
                proc.kill()
        raise SystemExit(130)
    finally:
        if runner is not None:
            runner.close()
        if pool is not None:
            pool.shutdown(cancel_futures=True)


if __name__ == '__main__':
    main()
