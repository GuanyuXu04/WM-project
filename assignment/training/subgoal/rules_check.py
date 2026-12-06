"""Identity test of the rule subgoaler on scripted episodes (stage-1 gate before any data collection).

Replays recorded scripted episodes block by block (privileged rows and integration states from
privileged.npz; qpos = state[1:54]), runs the rules with their hysteresis exactly as online, and compares
  * the rule's g1 type with labels.py's next keyframe (kept types only: the two midpoints are skipped),
    as a confusion matrix;
  * the latent of the synthesized (S1) g1 image with the recorded keyframe latent kf_z, in gap2 units
    (squared L2 / 39.6), against two reference scales:
      current   the current frame used as the goal (what a do-nothing subgoal would score),
      jitter    the real keyframe vs the block frames just before and after it (natural jitter);
  * the same for g2 against the keyframe after next.
Blocks within +-1 block (5 control steps) of a kept keyframe are excluded (the label flips there).
Default episodes: generator-val scenes (labels.gen_split) of scripted-train, nominal+recover first (plan
variation and interventions shift the scripted targets), then fail-allpos.

Initial gate: type agreement >= 95%, median <= 0.05, p90 <= 0.15 (nominal conditions).

  python -m assignment.training.subgoal.rules_check --out planning_eval/rules-check
  python -m assignment.training.subgoal.rules_check --limit 3 --out /tmp/rules-check   # smoke test
  python -m assignment.training.subgoal.rules_check --gate0 --limit 1                  # bit identity
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np

KEYFRAME_DATA = (('dataset/keyframes/scripted-train', 'dataset/keyframes/scripted-train-latents'),
                 ('dataset/keyframes/fail-allpos', 'dataset/keyframes/fail-allpos-latents'))
STRIDE = 5
ROW_KEYS = ('object_pose', 'object_velocity', 'object_bounds', 'object_contacts', 'object_table_contacts',
            'object_ground_contacts', 'object_hand_contacts', 'object_hand_normal_force', 'object_support',
            'object_table_support')


def episode_list(pairs, split='val', conditions=None, limit=None):
    """[(root, latents dir, index entry)] ordered nominal+recover first, then by condition and scene."""
    out = []
    for root, lat in pairs:
        index = json.loads((Path(lat)/'index.json').read_text())
        for e in index['episodes']:
            if split and e['gen_split'] != split:
                continue
            if conditions and e['condition'] not in conditions:
                continue
            out.append((Path(root), Path(lat), e))
    rank = lambda c: (0 if c == 'nominal+recover' else 1 if '@' not in c else 2, c)
    out.sort(key=lambda x: (rank(x[2]['condition']), x[0].name, x[2]['scene_seed']))
    return out[:limit] if limit else out


class Latents:
    """Lazily memory-mapped arrays of one keyframe-latents folder."""
    def __init__(self, path):
        self.path = Path(path)
        self.z = np.load(self.path/'z.npy', mmap_mode='r')
        self.kf_z = np.load(self.path/'kf_z.npy', mmap_mode='r')
        self.kf_type = np.load(self.path/'kf_type.npy')
        self.kf_step = np.load(self.path/'kf_step.npy')
        self.kf_flags = np.load(self.path/'kf_flags.npy')
        self.kf_object = np.load(self.path/'kf_object.npy')


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), median=float(np.median(x)), p90=float(np.percentile(x, 90)), mean=float(x.mean()))


def run(args):
    import mujoco
    from cube_pick.recording import scene_config
    from cube_pick.varied_boxes import VariedBoxEnv
    from assignment.training.subgoal.grasp_postures import Postures
    from assignment.training.subgoal.labels import POST_FAILURE
    from assignment.training.subgoal.render_encode import Encoder
    from assignment.training.subgoal.rules import (GAP2, KEPT, TID, Memory, Scene, classify, compose, render_tiled,
                                                   subgoal_specs)
    postures = Postures.load(args.postures) if args.postures and Path(args.postures).exists() else None
    if postures is None:
        print(f'warning: no postures file at {args.postures}; closed hands use the commanded targets', flush=True)
    episodes = episode_list(KEYFRAME_DATA if not args.data else [tuple(x.split(':')) for x in args.data],
                            args.split, args.conditions, args.limit)
    encoder = None if args.no_latents or args.gate0 else Encoder(args.model)
    lat_cache = {}
    kept_ids = np.array([TID[t] for t in KEPT])
    name = {TID[t]: t for t in KEPT}
    confusion = defaultdict(Counter)
    rows_out = []          # per evaluated block
    jitter = defaultdict(list)
    images_saved = Counter()
    out = Path(args.out) if args.out else None
    if out:
        (out/'images').mkdir(parents=True, exist_ok=True)
    env, env_seed, t0 = None, None, time.time()
    gate0 = []
    for ei, (root, lat_dir, e) in enumerate(episodes):
        lat = lat_cache.setdefault(str(lat_dir), Latents(lat_dir))
        rec_dir = root/'episodes'/e['episode_id']
        meta = json.loads((rec_dir/'metadata.json').read_text())
        if env is None or env_seed != e['scene_seed']:
            if env is not None:
                env.close()
            env = VariedBoxEnv(config=scene_config(meta), resolution=128)
            if args.gate0 or args.msaa:
                env.model.vis.quality.offsamples = int(args.msaa or 2)
            env_seed = e['scene_seed']
        with np.load(rec_dir/'privileged.npz') as f:
            arr = {k: f[k] for k in ROW_KEYS}
            states = f['integration_state']
        control = int(meta['control_steps'])
        n_frames = control//STRIDE+1
        assert n_frames == e['length'], (e['episode_id'], n_frames, e['length'])
        kf = np.arange(e['kf_start'], e['kf_start']+e['kf_count'])
        kf = kf[np.isin(lat.kf_type[kf], kept_ids)]
        kf_steps = lat.kf_step[kf]
        z_ep = np.asarray(lat.z[e['start']:e['start']+n_frames], np.float32)
        for j, s in zip(kf, kf_steps):           # natural jitter of the real keyframe latent
            for k in (s//STRIDE, s//STRIDE+1):
                if k < n_frames and abs(k*STRIDE-s) > 0:
                    jitter[name[int(lat.kf_type[j])]].append(
                        float(np.square(z_ep[k]-np.asarray(lat.kf_z[j], np.float32)).sum()/GAP2))
        scene = Scene.from_env(env, postures=postures)
        memory = Memory()
        scratch = mujoco.MjData(env.model)
        pending_imgs, pending_meta = [], []
        cache_key, cache_img = {}, {}
        for k in range(n_frames):
            t = k*STRIDE
            rows = [{key: arr[key][u] for key in ROW_KEYS} for u in range(max(0, t-30), t+1)]
            qpos = states[t][1:1+env.model.nq]
            decision, state = classify(rows, qpos, scene, memory)
            nxt = np.flatnonzero(kf_steps > t)
            if not len(nxt):
                continue
            j1 = nxt[0]
            near = np.abs(kf_steps-t) <= STRIDE
            if near.any():
                continue
            label1 = int(lat.kf_type[kf[j1]])
            confusion[name[label1]][decision.type1] += 1
            row = dict(episode=e['episode_id'], condition=e['condition'], block=k, label=name[label1],
                       rule=decision.type1, rule_box=decision.box1, label_box=int(lat.kf_object[kf[j1]]),
                       post_failure=bool(lat.kf_flags[kf[j1]] & POST_FAILURE), agree=name[label1] == decision.type1,
                       rule_name=decision.rule,
                       current=float(np.square(z_ep[k]-np.asarray(lat.kf_z[kf[j1]], np.float32)).sum()/GAP2))
            if len(nxt) > 1:
                row['label2'] = name[int(lat.kf_type[kf[nxt[1]]])]
                row['rule2'] = decision.type2
            rows_out.append(row)
            if encoder is None and not args.gate0:
                continue
            mujoco.mj_setState(env.model, env.data, states[t], mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(env.model, env.data)
            if args.gate0:
                live = np.concatenate(list(env.render()), axis=1)
                same = render_tiled(env, compose(scratch, env.model, env.data, None, scene))
                gate0.append(int(np.abs(live.astype(int)-same).max()))
                continue
            specs = subgoal_specs(decision, state, scene)
            imgs = []
            for slot, spec in enumerate(specs[:2 if len(nxt) > 1 and decision.valid2 else 1]):
                key = spec.key()
                if cache_key.get(slot) != key:
                    cache_key[slot] = key
                    cache_img[slot] = render_tiled(env, compose(scratch, env.model, env.data, spec, scene))
                imgs.append(cache_img[slot])
            pending_imgs += imgs
            pending_meta.append((len(rows_out)-1, len(imgs), kf[j1], kf[nxt[1]] if len(imgs) > 1 else None))
            if out and args.images and images_saved[name[label1]] < args.images and k % 7 == 0:
                images_saved[name[label1]] += 1
                s_kf = int(kf_steps[j1])
                mujoco.mj_setState(env.model, scratch, states[s_kf], mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_forward(env.model, scratch)
                real = render_tiled(env, scratch)
                now = np.concatenate(list(env.render()), axis=1)
                save_triptych(out/'images'/f'{name[label1]}_{images_saved[name[label1]]:02d}.png', now, imgs[0], real,
                              f"{e['episode_id']} block {k}: rule {decision.type1}(box {decision.box1}) "
                              f"| label {name[label1]} at step {s_kf}")
        if encoder is not None and pending_imgs:
            zs = encoder(np.stack(pending_imgs)).astype(np.float32)
            c = 0
            for r, m, j1, j2 in pending_meta:
                rows_out[r]['s1'] = float(np.square(zs[c]-np.asarray(lat.kf_z[j1], np.float32)).sum()/GAP2)
                if m > 1:
                    rows_out[r]['s1_g2'] = float(np.square(zs[c+1]-np.asarray(lat.kf_z[j2], np.float32)).sum()/GAP2)
                c += m
        if (ei+1) % 10 == 0 or ei == len(episodes)-1:
            agree = np.mean([r['agree'] for r in rows_out]) if rows_out else float('nan')
            print(json.dumps(dict(stage='rules_check', episodes=ei+1, of=len(episodes), blocks=len(rows_out),
                                  agree=round(float(agree), 4), seconds=round(time.time()-t0))), flush=True)
    if env is not None:
        env.close()
    if args.gate0:
        ok = bool(gate0) and max(gate0) == 0
        print(f'gate0 (msaa {args.msaa or 2}): {len(gate0)} blocks, max |pixel diff| = {max(gate0) if gate0 else None}'
              f'  -> {"PASS" if ok else "FAIL"}')
        return dict(gate0=dict(blocks=len(gate0), max_diff=max(gate0) if gate0 else None, ok=ok))
    return report(rows_out, confusion, jitter, out, KEPT)


def save_triptych(path, now, synth, real, text):
    from PIL import Image
    from assignment.training.planning.diag import title_bar
    w = now.shape[1]
    cols = [np.concatenate([title_bar(w, 18, title), img], 0)
            for title, img in (('now', now), ('synthesized g1 (S1)', synth), ('real next keyframe', real))]
    grid = np.concatenate([np.concatenate(cols, 1)], 0)
    grid = np.concatenate([title_bar(grid.shape[1], 20, text), grid], 0)
    Image.fromarray(grid).resize((grid.shape[1]*2, grid.shape[0]*2), Image.NEAREST).save(path)


def report(rows, confusion, jitter, out, kept):
    def group(sel):
        rs = [r for r in rows if sel(r)]
        d = dict(blocks=len(rs), agree=float(np.mean([r['agree'] for r in rs])) if rs else None,
                 current=stats([r['current'] for r in rs]))
        if any('s1' in r for r in rs):
            d['s1'] = stats([r['s1'] for r in rs if 's1' in r])
            d['s1_agree'] = stats([r['s1'] for r in rs if 's1' in r and r['agree']])
            d['s1_g2'] = stats([r['s1_g2'] for r in rs if 's1_g2' in r])
        if any('rule2' in r for r in rs):
            two = [r for r in rs if 'rule2' in r]
            d['agree2'] = float(np.mean([r['rule2'] == r['label2'] for r in two]))
        return d
    conditions = sorted({r['condition'] for r in rows})
    result = dict(
        all=group(lambda r: True),
        nominal=group(lambda r: r['condition'] == 'nominal+recover'),
        pre_failure=group(lambda r: not r['post_failure']),
        post_failure=group(lambda r: r['post_failure']),
        by_condition={c: group(lambda r, c=c: r['condition'] == c) for c in conditions},
        by_label={t: group(lambda r, t=t: r['label'] == t) for t in kept},
        jitter={t: stats(v) for t, v in jitter.items()},
        jitter_all=stats([x for v in jitter.values() for x in v]),
        confusion={t: dict(confusion[t]) for t in kept if confusion[t]},
        gate=dict(agree=.95, median=.05, p90=.15))
    nom = result['nominal'] if result['nominal']['blocks'] else result['all']
    s1 = nom.get('s1', {})
    result['gate']['pass'] = bool(nom['agree'] is not None and nom['agree'] >= .95 and s1.get('n') and
                                  s1['median'] <= .05 and s1['p90'] <= .15)
    text = format_report(result, kept)
    print(text)
    if out:
        (out/'report.json').write_text(json.dumps(result, indent=1))
        (out/'report.txt').write_text(text)
        with open(out/'blocks.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(r)+'\n')
    return result


def format_report(r, kept):
    f = lambda s: (f"med {s['median']:.3f}  p90 {s['p90']:.3f}" if s and s.get('n') else '   -')
    lines = ['RULE IDENTITY TEST (distances: squared L2 / gap2 39.6)', '']
    lines.append(f"{'group':>28} {'blocks':>7} {'agree':>6} {'agree2':>6}   {'S1 g1 vs kf_z':>20}   "
                 f"{'(agreeing)':>20}   {'S1 g2':>20}   {'current frame':>20}")
    groups = [('all', r['all']), ('nominal+recover', r['nominal']), ('pre-failure', r['pre_failure']),
              ('post-failure', r['post_failure'])] + [(c, v) for c, v in r['by_condition'].items()] + \
        [(f'label {t}', v) for t, v in r['by_label'].items()]
    for name, g in groups:
        if not g['blocks']:
            continue
        a2 = f"{g['agree2']:.3f}" if g.get('agree2') is not None else '   -'
        lines.append(f"{name:>28} {g['blocks']:>7} {g['agree']:>6.3f} {a2:>6}   {f(g.get('s1')):>20}   "
                     f"{f(g.get('s1_agree')):>20}   {f(g.get('s1_g2')):>20}   {f(g['current']):>20}")
    lines += ['', 'natural jitter (real keyframe vs the block frames around it):',
              '  all: '+f(r['jitter_all'])] + [f'  {t:>14}: {f(r["jitter"].get(t))}' for t in kept if t in r['jitter']]
    lines += ['', 'confusion (rows: label next keyframe, columns: rule g1):',
              ' '*15+''.join(f'{t[4:11]:>9}' for t in kept)]
    for t in kept:
        row = r['confusion'].get(t, {})
        n = sum(row.values())
        if n:
            lines.append(f'{t:>14} '+''.join(f'{row.get(u, 0)/n:>9.3f}' for u in kept)+f'   n={n}')
    g = r['gate']
    lines += ['', f"gate (nominal): agree >= {g['agree']}, median <= {g['median']}, p90 <= {g['p90']}  -> "
              + ('PASS' if g['pass'] else 'FAIL')]
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', nargs='+', default=None,
                   help='ROOT:LATENTS pairs (default: scripted-train and fail-allpos with their -latents folders)')
    p.add_argument('--split', default='val', help='gen_split of the scenes (val | train | "" for all)')
    p.add_argument('--conditions', nargs='+', default=None, help='Only these conditions (e.g. nominal+recover)')
    p.add_argument('--limit', type=int, default=None, help='First N episodes (in the order above)')
    p.add_argument('--postures', default='checkpoints/rules/grasp_postures.json')
    p.add_argument('--model', type=Path, default=Path('checkpoints/stack-baseline/smwm-c3.pt'))
    p.add_argument('--no-latents', action='store_true', help='Type agreement only (no synthesis, no GPU)')
    p.add_argument('--images', type=int, default=4, help='Side-by-side images per label type (needs --out)')
    p.add_argument('--msaa', type=int, default=None,
                   help='Offscreen multisampling (default: the model default 4, as the recorded kf_z were rendered)')
    p.add_argument('--gate0', action='store_true',
                   help='Check that composing with no edits reproduces the observation bit for bit (msaa 2)')
    p.add_argument('--out', default=None)
    args = p.parse_args()
    os.environ.setdefault('MUJOCO_GL', 'egl')
    run(args)


if __name__ == '__main__':
    main()
