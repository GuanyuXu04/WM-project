"""Merge evaluate.py --save-latents folders into one flat subgoal dataset (schema subgoal-data-v1).

Each input folder holds parts/scene_{seed}_s{ss}.npz (one episode, per-block rows), manifest.jsonl and
info.json. Several folders (DAgger rounds, collection batches) can be merged; all must share one encoder.

Output (rows = blocks, concatenated episode by episode):
  z.npy g1.npy g2.npy (R, 192) f16      raw encoder latents: frame, rule g1 / g2 (synthesized keyframes)
  g2_valid.npy (R,) bool                g2 is a real next keyframe (False after the last placement)
  type1.npy type2.npy box1.npy box2.npy (R,) i8   rule types (labels.TYPES ids) and boxes
  flags.npy (R,) u16                    bit0 post-failure, bit1 recovery active, bit2 driven by a subgoal network
  episode.npy (R,) i32                  index into index.json episodes
  placed.npy (R,) i8, step.npy (R,) i32, driver_goal.npy (R, 192) f16, qpos.npy (R, nq) f32   (extras)
  index.json  schema, encoder, gap2, types, sources, episodes [{id, scene_seed, sample_seed, split, condition,
              start, length, max_placed, source}] with split = labels.gen_split(scene_seed)

  python -m assignment.training.subgoal.pack dataset/subgoal/c0-a dataset/subgoal/c0-b --out dataset/subgoal/c0

A folder may still be collecting: finished part files are read, the one being written is skipped.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SCHEMA = 'subgoal-data-v1'
REQUIRED = ('z', 'g1', 'g2', 'g2_valid', 'type1', 'type2', 'box1', 'flags')
EXTRAS = ('box2', 'placed', 'step', 'driver_goal', 'qpos')
OPTIONAL = ('type1_raw', 'box1_raw')   # rules v3.1 state-only decision; packed only if every part has it


def read_manifest(folder):
    """Episodes of one --save-latents folder: manifest.jsonl rows (last row per episode wins), or the part
    files themselves when the manifest is missing (an interrupted run)."""
    folder = Path(folder)
    rows = {}
    if (folder/'manifest.jsonl').exists():
        for line in (folder/'manifest.jsonl').read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r['file']] = r
    for part in sorted((folder/'parts').glob('scene_*_s*.npz')):
        if part.name.endswith('.tmp.npz'):   # being written by a running collection
            continue
        name = f'parts/{part.name}'
        if name not in rows:
            seed, ss = part.stem[len('scene_'):].split('_s')
            rows[name] = dict(file=name, scene_seed=int(seed), sample_seed=int(ss), condition=None)
    return sorted(rows.values(), key=lambda r: (r['scene_seed'], r['sample_seed']))


def _rule_bands(info):
    """The rules.Bands overrides a collection ran with: info.json, else the run's report.json (older folders)."""
    if 'rule_bands' in info:
        return info['rule_bands']
    report = Path(info.get('run') or '')/'report.json'
    return json.loads(report.read_text()).get('rule_bands') if report.is_file() else None


def pack(folders, out, min_length=1):
    from assignment.training.subgoal.labels import TYPES, gen_split
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    infos = [json.loads((Path(f)/'info.json').read_text()) for f in folders]
    encoders = {i.get('encoder') for i in infos}
    if len(encoders) > 1:
        raise ValueError(f'inputs use different encoders: {encoders}')
    arrays = {k: [] for k in REQUIRED+EXTRAS+OPTIONAL}
    have_optional = {k: True for k in OPTIONAL}
    episodes, start = [], 0
    for folder, info in zip(folders, infos):
        for r in read_manifest(folder):
            path = Path(folder)/r['file']
            if not path.exists():
                continue
            with np.load(path) as f:
                d = {k: f[k] for k in f.files}
            n = len(d['z'])
            if n < min_length:
                continue
            for k in REQUIRED+EXTRAS:
                arrays[k].append(d[k])
            for k in OPTIONAL:
                if k in d:
                    arrays[k].append(d[k])
                else:
                    have_optional[k] = False
            episodes.append(dict(id=f"{Path(folder).name}/scene_{r['scene_seed']}_s{r['sample_seed']}",
                                 scene_seed=int(r['scene_seed']), sample_seed=int(r['sample_seed']),
                                 split=gen_split(r['scene_seed']), condition=r.get('condition') or info.get('condition'),
                                 start=start, length=n, max_placed=r.get('max_placed'), source=str(folder)))
            start += n
    if not episodes:
        raise ValueError('no episodes found')
    for k, v in arrays.items():
        if k in OPTIONAL and not have_optional[k]:
            continue
        np.save(out/f'{k}.npy', np.concatenate(v))
    np.save(out/'episode.npy', np.concatenate([np.full(e['length'], i, np.int32) for i, e in enumerate(episodes)]))
    bands = [_rule_bands(i) for i in infos]
    if len({json.dumps(b, sort_keys=True) for b in bands}) > 1:
        raise ValueError(f'inputs were labelled with different rule bands: {bands}')
    index = dict(schema=SCHEMA, rows=start, encoder=encoders.pop(), gap2=float(infos[0].get('gap2', 39.6)),
                 rule_bands=bands[0],
                 types=list(TYPES), sources=[dict(folder=str(f), **{k: i.get(k) for k in
                                                                    ('kind', 'policy', 'config', 'subgoal_net', 'run')})
                                              for f, i in zip(folders, infos)],
                 episodes=episodes)
    (out/'index.json').write_text(json.dumps(index, indent=1))
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='+', type=Path, help='evaluate.py --save-latents folders')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--min-length', type=int, default=1, help='Skip episodes with fewer blocks')
    args = p.parse_args()
    index = pack(args.folders, args.out, args.min_length)
    split = {s: sum(e['split'] == s for e in index['episodes']) for s in ('train', 'val')}
    rows = {s: sum(e['length'] for e in index['episodes'] if e['split'] == s) for s in ('train', 'val')}
    print(f"{len(index['episodes'])} episodes, {index['rows']} rows -> {args.out}   "
          f"(gen_split train {split['train']} episodes / {rows['train']} rows, val {split['val']} / {rows['val']})")


if __name__ == '__main__':
    main()
