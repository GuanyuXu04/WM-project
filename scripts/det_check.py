"""Where does run-to-run divergence start? Light GPU test (~1 min, <2 GB).

    python scripts/det_check.py            # 1st process: writes planning_eval/det_check.npz
    python scripts/det_check.py            # 2nd process: also compares against that file

Checks, on the initial state of 8 val scenes (no action taken yet):
  render  re-render the same physics state 10x in one process: distinct frames / max pixel diff
  cross   frame from this process vs the saved one from the previous process
  encode  same frames encoded twice, and inside a different batch: bit-identical latents?
"""
import os, sys, hashlib
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from assignment.training.planning import evaluate as ev

SCENES, K, OUT = list(range(100035, 100043)), 10, 'planning_eval/det_check.npz'
task = dict(target_count=4, horizon=1795, terminate_on_ground=False)
frames = []
for s in SCENES:
    e = ev.EpisodeEnv(s, task, 128)
    fs = [e.observe()[0].copy() for _ in range(K)]
    h = {hashlib.md5(f.tobytes()).hexdigest() for f in fs}
    dmax = max(int(np.abs(f.astype(int)-fs[0]).max()) for f in fs)
    npx = max(int((f != fs[0]).any(-1).sum()) for f in fs)
    print(f'render scene {s}: {len(h)} distinct frames of {K}, max |pixel diff| {dmax}, differing pixels {npx}')
    frames.append(fs[0]); e.env.env.close() if hasattr(e.env.env, 'close') else None
frames = np.stack(frames)

if os.path.exists(OUT):
    old = np.load(OUT)['frames']
    for s, a, b in zip(SCENES, frames, old):
        n = int((a != b).any(-1).sum())
        print(f'cross  scene {s}: {"identical" if n == 0 else f"{n} pixels differ (max {int(np.abs(a.astype(int)-b).max())})"} vs previous process')
else:
    np.savez_compressed(OUT, frames=frames)
    print(f'saved {OUT}; run me again in a NEW process for the cross-process check')

a = ev.make_agent('goal-fwd', str(ev.DEFAULT_CHECKPOINT), str(ev.DEFAULT_WORLD_MODEL), dict(candidates=16, tau=.25))
with torch.no_grad():
    z1, z2 = a._encode(frames), a._encode(frames)
    z3 = a._encode(np.concatenate([frames[::-1], frames]))[len(frames):]   # same frames, other batch
    z4 = torch.cat([a._encode(f[None]) for f in frames])                    # batch of 1
for tag, z in (('repeat', z2), ('other batch', z3), ('batch of 1', z4)):
    print(f'encode {tag:11s}: bit-identical {bool((z == z1).all())}, max |dz| {float((z-z1).abs().max()):.2e}')
