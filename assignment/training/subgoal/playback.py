"""Play back recorded scripted episodes as high-resolution videos with their keyframe subgoals.

Visualization only. Re-renders every frame from the saved integration states (collect.py
--no-render output) at --size px per view. Each video frame:
  top     live front|side view; HUD with condition, step, controller phase, stacked boxes, held box,
          recent events, and a red banner for ~3 s after a failure/recovery event
  bottom  the current subgoal = the next keyframe after this step (labels.episode_keyframes), rendered
          at the same resolution, with its type, box, step, time-to-go and failure flags
  strip   timeline: keyframe ticks coloured by type, failure events in red, white cursor = now

Per condition, --per-condition episodes are chosen: those with a recovery first (--select recovery)
or uniformly at random (--select random), deterministic given --seed. Episodes of the same scene
share one renderer. Output: <out>/<condition-slug>/<episode_id>.mp4 and <out>/index.json.

Example:
  python -m assignment.training.subgoal.playback --data dataset/keyframes/scripted-train \
    --out dataset/keyframes/playback --per-condition 30
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

FAILURE_CONTROLLER = ('failed_grasp', 'recovery', 'intervention', 'sweep_intervention')
FAILURE_PHYSICAL = ('grasp_failure', 'drop', 'collapse', 'ground_fall')
BANNER_STEPS = 30
# Ten distinguishable colours, one per keyframe type (labels.TYPES order).
PALETTE = np.array([(66, 135, 245), (0, 200, 220), (40, 200, 90), (170, 220, 40), (250, 220, 50),
                    (250, 150, 40), (240, 80, 160), (170, 90, 240), (200, 200, 200), (120, 120, 255)], np.uint8)


PHASE_TEXT = dict(
    clear='rising to a safe height', approach='moving above the {box}', descend='descending onto the {box}',
    close='closing the fingers on the {box}', lift='lifting the {box}', transport='carrying the {box} to the tower',
    lower='lowering the {box} onto the tower', release='opening the fingers to let go of the {box}',
    retreat='raising the hand away from the {box}', settle='holding still while the tower settles',
    failed_grasp='grasp failed: raising the hand', withdraw='done: withdrawing the hand',
    verify='done: hands-off stability check')
KEYFRAME_TEXT = (
    'hand above the {box}, about to descend', 'fingers around the {box}, about to close',
    '{box} grasped, about to lift', '{box} lifted, about to carry it', 'halfway carrying the {box} to the tower',
    '{box} above the tower, about to lower it', '{box} on the tower, about to let go',
    '{box} released, about to raise the hand', 'hand raised, about to head to the next box',
    'halfway to the {box}')
LEGEND = ('above the box', 'fingers around box', 'box grasped', 'box lifted', 'halfway carrying',
          'above the tower', 'box on the tower', 'box released', 'hand raised', 'halfway back')
PANEL_WIDTH = 480
INTERVENTION_TEXT = dict(weak_grip='weak grip injected on the {box}', early_release='early release injected on the {box}',
                         offset='placement offset injected on the {box}', shuffled_order='box order shuffled')
EVENT_TEXT = dict(
    failed_grasp='controller gave up the grasp of the {box}', grasp_failure='{box} slipped / was not lifted',
    drop='{box} dropped', collapse='{box} fell (tower collapse)', ground_fall='{box} fell off the table',
    sweep_intervention='hand path lowered into the tower (with the {box})')
CONDITION_MODE = dict(weak_grip='weak grip on the 2nd box', early_release='early release of the 2nd box',
                      offset='2nd box placed off-centre', shuffled_order='shuffled box order')


def describe_condition(condition):
    text, flags = condition, []
    while text.endswith(('+recover', '+vary', '+sweep')):
        text, _, flag = text.rpartition('+')
        flags.append(flag)
    noise, _, mode = text.partition('@')
    parts = [CONDITION_MODE[mode]] if mode in CONDITION_MODE else []
    if noise not in ('nominal', 'none'):
        parts.append('action noise '+noise.split(':')[1].split(',')[0])
    if 'sweep' in flags:
        parts.append('hand path lowered into the tower')
    if 'vary' in flags:
        parts.append('jittered speed/grasp')
    if not parts:
        parts.append('clean scripted run')
    if 'recover' in flags:
        parts.append('recovery on')
    return ', '.join(parts)


def box_names(meta):
    """Human names per box: colour + short/tall, plus footprint (or index) when that is ambiguous."""
    objects = meta['scene']['objects']
    base = [f"{o['material']} {'short' if o['size'][2] < .07 else 'tall'} box" for o in objects]
    names = []
    for i, (name, o) in enumerate(zip(base, objects)):
        if base.count(name) > 1:
            name = name.replace(' box', f" box ({o['size'][0]*100:.0f} cm)")
        names.append(name)
    return [n if names.count(n) == 1 else f'{n} #{i}' for i, n in enumerate(names)]


def config_box_names(config):
    """box_names for a live environment's scene config."""
    return box_names(dict(scene=dict(objects=[dict(material=o.material, size=tuple(o.size)) for o in config.objects])))


# Keyframe descriptions without a box name (the generator predicts the type, not which box).
GENERIC_TEXT = ('hand above a box, about to descend', 'fingers around a box, about to close',
                'box grasped, about to lift', 'box lifted, about to carry it', 'halfway carrying the box to the tower',
                'box above the tower, about to lower it', 'box on the tower, about to let go',
                'box released, about to raise the hand', 'hand raised, about to head to the next box',
                'halfway to the next box')


def describe_event(step, kind, obj, extra, names):
    box = names[obj] if obj is not None and 0 <= obj < len(names) else 'box'
    if kind == 'intervention':
        text = INTERVENTION_TEXT.get(extra.get('mode'), 'perturbation injected on the {box}')
    elif kind == 'recovery':
        failed = extra.get('failed_object')
        box = names[failed] if failed is not None else box
        text = f"recovery #{extra.get('retry', '?')}: re-planning, retrying the {{box}}"
    else:
        text = EVENT_TEXT.get(kind, kind)
    return f'{step*.1:.1f} s  '+text.format(box=box)


def slug(text):
    return text.replace(':', '-').replace('@', '-at-').replace('+', '-').replace('.', 'p').replace(',', '_')


def choose(records, roots, per_condition, select, seed):
    """{condition: [(root, record, meta)]}, recovery episodes first when select == 'recovery'."""
    by_condition = {}
    for root, r in zip(roots, records):
        by_condition.setdefault(r['condition'], []).append((root, r))
    rng = np.random.default_rng(seed)
    chosen = {}
    for condition, items in sorted(by_condition.items()):
        order = rng.permutation(len(items))
        items = [items[i] for i in order]
        with_meta = []
        for root, r in items:
            meta = json.loads((root/r['metadata']).read_text())
            with_meta.append((root, r, meta))
            if select == 'random' and len(with_meta) >= per_condition:
                break
        if select == 'recovery':
            recovered = lambda m: any(e.get('phase') == 'recovery' for e in m.get('controller_events') or ())
            with_meta.sort(key=lambda x: not recovered(x[2]))  # stable: random order within each group
        chosen[condition] = with_meta[:per_condition]
    return chosen


def timeline(width, height, total, keys, failures, now):
    strip = np.full((height, width, 3), 30, np.uint8)
    x = lambda t: min(width-1, int(t/max(1, total)*width))
    for k in keys:
        strip[height//3:, x(k.step)] = PALETTE[k.type]
    for t in failures:
        strip[:height//2, max(0, x(t)-1):x(t)+1] = (230, 40, 40)
    strip[:, max(0, x(now)-1):x(now)+2] = 255
    return strip


def episode_video(root, record, meta, env, renderer, out_path, args):
    import imageio.v2 as imageio
    import mujoco
    from assignment.training.data.recording import STATE_SPEC
    from assignment.training.planning.diag import border, text_panel, title_bar
    from assignment.training.subgoal.labels import (FAILED_ATTEMPT, POST_FAILURE, TYPES, episode_keyframes,
                                                    held_objects)
    with np.load(root/record['privileged']) as f:
        truth = {k: f[k] for k in ('integration_state', 'phases', 'hand_point', 'object_pose', 'object_table_contacts',
                                   'object_contacts', 'object_hand_contacts', 'object_bounds',
                                   'stable_component_mask')}
    control = int(meta['control_steps'])
    keys = episode_keyframes(truth['phases'], truth['hand_point'], truth['object_pose'], control,
                             meta.get('controller_events'))
    kf_steps = np.array([k.step for k in keys], np.int64)
    held = held_objects(truth)
    stacked = truth['stable_component_mask'].sum(-1)
    events = sorted([(int(e['step']), e['phase'], e.get('object_index'), e) for e in meta.get('controller_events') or ()
                     if e.get('phase') in FAILURE_CONTROLLER] +
                    [(int(e['step']), e['event'], e.get('object'), e) for e in meta.get('events') or ()
                     if e.get('event') in FAILURE_PHYSICAL], key=lambda e: e[0])
    names = box_names(meta)
    said = [describe_event(s_, n, o, x, names) for s_, n, o, x in events]
    data = mujoco.MjData(env.model)

    def render(t):
        mujoco.mj_setState(env.model, data, truth['integration_state'][t], STATE_SPEC)
        mujoco.mj_forward(env.model, data)
        return renderer.render(data)
    size = renderer.size
    subgoals = {}
    blank = np.zeros((size, 2*size, 3), np.uint8)
    end = len(truth['integration_state'])-1 if args.include_finalize else control
    steps = list(range(0, end+1, args.every))
    if steps[-1] != end:
        steps.append(end)
    writer = imageio.get_writer(out_path, fps=args.fps, codec='libx264', quality=8, macro_block_size=16,
                                ffmpeg_params=['-movflags', '+faststart'])
    final = record['outcome']['scored_object_count']
    plural = lambda n, word: f"{n} {word}{'' if n == 1 else 'es'}"
    episode = [('heading', 'EPISODE'), ('title', describe_condition(record['condition']).capitalize()),
               ('muted', f"scene {record['scene_seed']}   ·   final result: {plural(final, 'box')} stacked")]
    bar_h, strip_h = 24, 32
    height = 2*bar_h+2*size+strip_h
    legend = text_panel(PANEL_WIDTH, 178, [
        ('heading', 'TIMELINE (under the views)'),
        ('swatches', [(tuple(int(c) for c in PALETTE[i]), name) for i, name in enumerate(LEGEND)], 2),
        ('muted', 'red tick = failure event   ·   white bar = now')])
    now_bar = title_bar(2*size, bar_h, 'NOW  —  front camera  |  side camera')
    try:
        for t in steps:
            label = str(truth['phases'][t]) if t < len(truth['phases']) else 'verify'
            obj_text, _, phase = label.rpartition('/')
            obj = int(obj_text.split('_')[-1]) if obj_text.startswith('object_') else None
            doing = PHASE_TEXT.get(phase, phase).format(box=names[obj] if obj is not None else 'box')
            live = render(t)
            recent = [i for i, e in enumerate(events) if 0 <= t-e[0] < BANNER_STEPS]
            if recent:
                live = border(live, (220, 40, 40))
            items = episode+[
                ('heading', f'NOW   ·   t = {t*.1:.1f} s'), ('strong', doing[0].upper()+doing[1:]),
                ('body', f'Tower: {plural(int(stacked[t]), "box")}'),
                ('body', 'Holding: '+(f'the {names[held[t]]}' if held[t] >= 0 else 'nothing'))]
            j = int(np.searchsorted(kf_steps, t, side='right'))
            if j < len(keys):
                k = keys[j]
                color = tuple(int(c) for c in PALETTE[k.type])
                if j not in subgoals:
                    subgoals = {j: render(k.step)}  # keep only the current one in memory
                goal_text = KEYFRAME_TEXT[k.type].format(box=names[k.object])
                items += [('heading', f'NEXT SUBGOAL   ·   {j+1} of {len(keys)}', color),
                          ('strong', goal_text[0].upper()+goal_text[1:], color),
                          ('muted', f'reached in {(k.step-t)*.1:.1f} s   (at t = {k.step*.1:.1f} s)')]
                items += [('note', text) for bit, text in ((POST_FAILURE, 'Comes after an earlier failure'),
                                                           (FAILED_ATTEMPT, 'This attempt will fail'))
                          if k.flags & bit]
                goal_view, goal_bar = subgoals[j], title_bar(2*size, bar_h, 'SUBGOAL  —  the scene at the next '
                                                             f'keyframe ({LEGEND[k.type]})', color)
            else:
                items += [('heading', 'NEXT SUBGOAL'), ('muted', 'none: the last keyframe has passed')]
                goal_view, goal_bar = blank, title_bar(2*size, bar_h, 'SUBGOAL  —  none')
            past = [i for i, e in enumerate(events) if e[0] <= t]
            items.append(('heading', 'EVENTS SO FAR (newest first)'))
            items += [('alert' if i in recent else 'body' if n == 0 else 'muted', said[i])
                      for n, i in enumerate(reversed(past[-5:]))] or [('muted', 'none yet')]
            if len(past) > 5:
                items.append(('muted', f'… and {len(past)-5} earlier'))
            strip = timeline(2*size, strip_h, end, keys, [e[0] for e in events], t)
            left = np.concatenate([now_bar, live, goal_bar, goal_view, strip], axis=0)
            panel = np.concatenate([text_panel(PANEL_WIDTH, height-len(legend), items), legend], axis=0)
            writer.append_data(np.concatenate([left, panel], axis=1))
    finally:
        writer.close()
    return dict(episode_id=record['episode_id'], condition=record['condition'], scene_seed=record['scene_seed'],
                outcome=record['outcome_class'], boxes=record['outcome']['scored_object_count'],
                keyframes=len(keys), recoveries=sum(e[1] == 'recovery' for e in events), events=said,
                video=str(out_path))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True, help='collect.py output folders')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--per-condition', type=int, default=30)
    p.add_argument('--select', choices=('recovery', 'random'), default='recovery')
    p.add_argument('--conditions', nargs='*', default=None, help='Only these conditions (default: all)')
    p.add_argument('--size', type=int, default=384, help='Pixels per camera view')
    p.add_argument('--every', type=int, default=2, help='Render every N control steps (1 = full 10 Hz)')
    p.add_argument('--fps', type=float, default=10., help='Video frame rate (10 with --every 2 = 2x real time)')
    p.add_argument('--include-finalize', action='store_true', help='Also show the post-STOP withdrawal')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    from cube_pick.recording import scene_config
    from cube_pick.varied_boxes import VariedBoxEnv
    from assignment.training.planning.diag import DiagRenderer
    records, roots = [], []
    for root in args.data:
        for r in json.loads((root/'manifest.json').read_text())['episodes']:
            if r['execution_status'] == 'ok' and (not args.conditions or r['condition'] in args.conditions):
                records.append(r)
                roots.append(root)
    chosen = choose(records, roots, args.per_condition, args.select, args.seed)
    jobs = sorted(((r['scene_seed'], c, root, r, m) for c, items in chosen.items() for root, r, m in items),
                  key=lambda j: (j[0], j[1]))
    print(json.dumps(dict(stage='start', videos=len(jobs), conditions={c: len(v) for c, v in chosen.items()})),
          flush=True)
    index, env, renderer, scene, t0 = [], None, None, None, time.time()
    try:
        for n, (seed, condition, root, record, meta) in enumerate(jobs):
            out_path = args.out/slug(condition)/f"{record['episode_id']}.mp4"
            if out_path.exists():
                continue
            if seed != scene:
                if renderer is not None:
                    renderer.close()
                    env.close()
                env = VariedBoxEnv(config=scene_config(meta), resolution=128)
                renderer, scene = DiagRenderer(env, args.size), seed
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_name(out_path.stem+'.tmp.mp4')
            entry = episode_video(root, record, meta, env, renderer, tmp, args)
            tmp.replace(out_path)
            entry['video'] = str(out_path)
            index.append(entry)
            print(json.dumps(dict(stage='video', done=n+1, of=len(jobs), episode=record['episode_id'],
                                  recoveries=entry['recoveries'], seconds=round(time.time()-t0))), flush=True)
    finally:
        if renderer is not None:
            renderer.close()
            env.close()
    old = json.loads((args.out/'index.json').read_text()) if (args.out/'index.json').exists() else []
    done = {e['episode_id'] for e in index}
    (args.out/'index.json').write_text(json.dumps([e for e in old if e['episode_id'] not in done]+index, indent=1))


if __name__ == '__main__':
    main()
