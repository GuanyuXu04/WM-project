"""Can the render jitter be cancelled? Light GPU test (~1-2 min). Run twice, in two processes:

    python scripts/det_check2.py

For the initial state of 8 val scenes (default rendering, and with shadows off):
  flips    per render, how many pixels differ from the per-pixel mode of N=30 renders, and the
           worst per-pixel flip rate (a median of k renders is stable iff that rate is well < 50%)
  medK     per-pixel median of k renders, taken over disjoint groups in this process: all identical?
  cross    that median vs the one saved by the previous process
  shift    (shadows off only) encoder latent change vs default rendering, relative to the shift a
           +-1 jitter frame causes: tells whether shadows-off would be a distribution shift
"""
import os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.getcwd())
import numpy as np, torch, mujoco
from assignment.training.planning import evaluate as ev

SCENES, N, KS, OUT = list(range(100035, 100043)), 30, (3, 5, 9), 'planning_eval/det_check2.npz'
task = dict(target_count=4, horizon=1795, terminate_on_ground=False)
old = dict(np.load(OUT)) if os.path.exists(OUT) else None
save, raw = {}, {}

for shadow in (1, 0):
    tag = 'shadow-on ' if shadow else 'shadow-off'
    for s in SCENES:
        e = ev.EpisodeEnv(s, task, 128)
        e.observe()  # creates the renderer
        e.env.env.renderer._scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadow
        fs = np.stack([e.observe()[0] for _ in range(N)]).astype(np.int16)  # (N, H, W, 3)
        mode = np.median(fs, 0)  # values are base or base+-1, so the median is the mode
        flip = (fs != mode).any(-1)  # (N, H, W)
        meds = {k: [np.median(fs[i:i+k], 0) for i in range(0, N-k+1, k)] for k in KS}
        stable = {k: all((m == meds[k][0]).all() for m in meds[k]) for k in KS}
        ys, xs = np.nonzero(flip.any(0))
        where = sorted({('front' if x < 128 else 'side') for x in xs})
        line = (f'{tag} {s}: flipped px/render mean {flip.sum((1, 2)).mean():.1f} max {flip.sum((1, 2)).max()}, '
                f'jittery px {len(ys)} ({",".join(where) or "-"}), worst flip rate {flip.mean(0).max():.2f}, '
                + ' '.join(f'med{k} stable={stable[k]}' for k in KS))
        key = f'{shadow}_{s}'
        save[key] = meds[9][0].astype(np.uint8)
        if old is not None and key in old:
            n = int((old[key] != save[key]).any(-1).sum())
            line += f', cross med9: {"identical" if n == 0 else f"{n} px differ"}'
        print(line, flush=True)
        raw[key] = (fs[0].astype(np.uint8), mode.astype(np.uint8))
        e.env.env.close() if hasattr(e.env.env, 'close') else None
np.savez_compressed(OUT, **save)

a = ev.make_agent('goal-fwd', str(ev.DEFAULT_CHECKPOINT), str(ev.DEFAULT_WORLD_MODEL), dict(candidates=16, tau=.25))
enc = lambda x: a._encode(np.stack(x))
with torch.no_grad():
    base = enc([raw[f'1_{s}'][1] for s in SCENES])
    jit = enc([raw[f'1_{s}'][0] for s in SCENES])
    off = enc([raw[f'0_{s}'][1] for s in SCENES])
dj, do = (jit-base).norm(dim=1), (off-base).norm(dim=1)
print('latent |dz| from one jittered render  :', np.round(dj.cpu().numpy(), 4))
print('latent |dz| shadows off vs on        :', np.round(do.cpu().numpy(), 4), f'(latent norm ~{float(base.norm(dim=1).mean()):.1f})')
