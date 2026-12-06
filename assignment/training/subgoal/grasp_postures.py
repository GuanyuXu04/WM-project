"""Grasp profiles and calibrated hand postures for the rule subgoaler's synthesized subgoal images.

grasp_profile(env, i)  the scripted controller's grasp profile for box i (grasp centre in the hand frame,
                       open and closed finger targets), replicating VariedBoxController.select for the
                       nominal plan: size-interpolated calibration, flexion margins by material and edge.
                       The commanded closed targets are never reached (the box blocks the fingers), so
                       synthesized "closed hand" images use the calibrated postures below instead.

Calibration (one-off, minutes): medians over scripted keyframes of the real finger joints and of the box
centre relative to the wrist slide position, per (edge, height, material, keyframe type), from
dataset/keyframes/scripted-train-latents (kf_joints, kf_pose, kf_type, kf_object). Only generator-train
episodes of non-intervention conditions, and keyframes outside failed attempts, are used.

  python -m assignment.training.subgoal.grasp_postures \\
      --data dataset/keyframes/scripted-train-latents --out checkpoints/rules/grasp_postures.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

SCHEMA = 'grasp-postures-v1'
FLEX = ('PIP', 'DIP', 'IP', 'MCP_FE')
DEFAULT_PATH = Path('checkpoints/rules/grasp_postures.json')


def _calibration():
    from cube_pick.sharpa import ROOT
    if '_cal' not in _calibration.__dict__:
        _calibration._cal = json.loads((ROOT/'assets/sharpa-size-grasps.json').read_text())
    return _calibration._cal


def grasp_profile(env, i):
    """dict(center (3,), open (22,), closed (22,)) for box i, as VariedBoxController.select sets them
    (nominal plan: no intervention, no plan variation). Pure: reads env.config, joint names and limits."""
    spec = env.config.objects[i]
    if spec.shape not in ('cube', 'cuboid'):
        raise ValueError('grasp_profile covers the box scenes only')
    profiles = _calibration()['profiles']
    sizes = np.array([r['edge_mm'] for r in profiles])/1000
    out = {key: np.array([np.interp(spec.size[0], sizes, column) for column in np.array([r[key] for r in profiles]).T])
           for key in ('grasp_center_local', 'open', 'closed')}
    names = env.joint_names[3:]
    flex = np.array([n.endswith(FLEX) for n in names])
    low, high = env.low[3:], env.high[3:]
    closed = out['closed'].copy()
    bias = .2 if spec.material == 'purple' else .1          # BoxStackController.select
    closed[flex] += bias
    closed = np.clip(closed, low, high)
    if spec.size[0] >= .060:                                  # VariedBoxController.select
        closed[flex] += .3-bias
        closed = np.clip(closed, low, high)
    return dict(center=out['grasp_center_local'], open=out['open'], closed=closed)


def spec_key(spec):
    return f'{round(spec.size[0]*1000)}x{round(spec.size[2]*1000)}/{spec.material}'


class Postures:
    """Lookup of calibrated postures: fingers(spec, type) (22,) and box_offset(spec, type) (3,)
    (box centre minus wrist slide position). Falls back to the same footprint and height (any material),
    then to the type's pooled median, then to None."""

    def __init__(self, data):
        if data.get('schema') != SCHEMA:
            raise ValueError(f'not a {SCHEMA} file')
        self.data = data
        self.entries = {(e['key'], e['type']): e for e in data['entries']}
        self.pooled = {e['type']: e for e in data['pooled']}
        self.by_shape = defaultdict(list)
        for e in data['entries']:
            self.by_shape[(e['key'].split('/')[0], e['type'])].append(e)

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        return cls(json.loads(Path(path).read_text()))

    def entry(self, spec, kf_type):
        e = self.entries.get((spec_key(spec), kf_type))
        if e is None:
            same = self.by_shape.get((spec_key(spec).split('/')[0], kf_type))
            if same:
                e = dict(fingers=np.median([x['fingers'] for x in same], 0).tolist(),
                         box_offset=np.median([x['box_offset'] for x in same], 0).tolist())
        return e or self.pooled.get(kf_type)

    def fingers(self, spec, kf_type):
        e = self.entry(spec, kf_type)
        return None if e is None else np.asarray(e['fingers'])

    def box_offset(self, spec, kf_type):
        e = self.entry(spec, kf_type)
        return None if e is None or e.get('box_offset') is None else np.asarray(e['box_offset'])


def calibrate(data_dir, limit_episodes=None, conditions_exclude=('@',)):
    """Medians per (spec key, keyframe type) from a keyframe-latents folder."""
    from cube_pick.varied_boxes import varied_box_scene
    from assignment.training.subgoal.labels import FAILED_ATTEMPT, TYPES
    data_dir = Path(data_dir)
    index = json.loads((data_dir/'index.json').read_text())
    keep = [k for k, e in enumerate(index['episodes'])
            if e['gen_split'] == 'train' and not any(c in e['condition'] for c in conditions_exclude)]
    if limit_episodes:
        keep = keep[:limit_episodes]
    kf_type = np.load(data_dir/'kf_type.npy')
    kf_object = np.load(data_dir/'kf_object.npy')
    kf_flags = np.load(data_dir/'kf_flags.npy')
    joints = np.load(data_dir/'kf_joints.npy', mmap_mode='r')
    pose = np.load(data_dir/'kf_pose.npy', mmap_mode='r')
    groups = defaultdict(lambda: dict(fingers=[], box_offset=[]))
    configs = {}
    for k in keep:
        e = index['episodes'][k]
        seed = int(e['scene_seed'])
        if seed not in configs:
            configs[seed] = varied_box_scene(seed)
        objects = configs[seed].objects
        rows = np.arange(e['kf_start'], e['kf_start']+e['kf_count'])
        rows = rows[(kf_flags[rows] & FAILED_ATTEMPT) == 0]
        for r in rows:
            t, obj = int(kf_type[r]), int(kf_object[r])
            if obj < 0 or TYPES[t] in ('mid_transport', 'mid_return'):
                continue
            g = groups[(spec_key(objects[obj]), TYPES[t])]
            g['fingers'].append(np.asarray(joints[r, 3:], np.float64))
            g['box_offset'].append(np.asarray(pose[r, obj, :3], np.float64)-np.asarray(joints[r, :3], np.float64))
    entries, pooled = [], defaultdict(lambda: dict(fingers=[], box_offset=[]))
    for (key, t), g in sorted(groups.items()):
        f, o = np.array(g['fingers']), np.array(g['box_offset'])
        entries.append(dict(key=key, type=t, n=len(f), fingers=np.median(f, 0).round(5).tolist(),
                            box_offset=np.median(o, 0).round(5).tolist(),
                            fingers_mad=float(np.median(np.abs(f-np.median(f, 0)))),
                            box_offset_mad_m=float(np.median(np.linalg.norm(o-np.median(o, 0), axis=-1)))))
        pooled[t]['fingers'] += g['fingers']
        pooled[t]['box_offset'] += g['box_offset']
    pooled = [dict(type=t, n=len(g['fingers']), fingers=np.median(g['fingers'], 0).round(5).tolist(),
                   box_offset=np.median(g['box_offset'], 0).round(5).tolist()) for t, g in sorted(pooled.items())]
    return dict(schema=SCHEMA, source=str(data_dir), episodes=len(keep), entries=entries, pooled=pooled,
                note='box_offset = box centre - wrist slide qpos (m); fingers = 22 finger joint qpos (rad)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('dataset/keyframes/scripted-train-latents'))
    p.add_argument('--out', type=Path, default=DEFAULT_PATH)
    p.add_argument('--limit-episodes', type=int, default=None, help='Use only the first N episodes (smoke test)')
    args = p.parse_args()
    t0 = time.time()
    out = calibrate(args.data, args.limit_episodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f'{out["episodes"]} episodes -> {len(out["entries"])} (spec, type) entries in {time.time()-t0:.1f} s: {args.out}')
    print(f'{"spec":>16} {"type":>14} {"n":>5} {"finger MAD":>10} {"offset MAD mm":>13}  box offset (mm)')
    for e in out['entries']:
        print(f'{e["key"]:>16} {e["type"]:>14} {e["n"]:>5} {e["fingers_mad"]:>10.3f} {e["box_offset_mad_m"]*1000:>13.1f}  '
              + ' '.join(f'{x*1000:7.1f}' for x in e['box_offset']))


if __name__ == '__main__':
    main()
