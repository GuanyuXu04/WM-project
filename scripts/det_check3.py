"""Is there a shadow setting that renders deterministically but stays close to the default images?
Light GPU test (~2-3 min, one process):

    python scripts/det_check3.py

For each rendering variant, on the initial state of 8 val scenes, 20 renders each:
  jitter  max pixels differing from the first render (0 = deterministic)
  shift   mean / max encoder latent |dz| vs the default rendering's modal image. For scale: one
          jittered default render moves the latent ~0.04, shadows off ~2.3 (latent norm ~7.1)
"""
import os, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.getcwd())
import numpy as np, torch, mujoco
from assignment.training.planning import evaluate as ev

SCENES, N = list(range(100035, 100043)), 20
task = dict(target_count=4, horizon=1795, terminate_on_ground=False)


def render(scene, quality=None, cast=None):
    e = ev.EpisodeEnv(scene, task, 128)
    m = e.env.env.model
    for k, v in (quality or {}).items():  # must be set before the renderer is created
        setattr(m.vis.quality, k, v)
    if cast is not None:
        m.light_castshadow[:] = cast
    fs = np.stack([e.observe()[0] for _ in range(N)]).astype(np.int16)
    e.env.env.close() if hasattr(e.env.env, 'close') else None
    return np.median(fs, 0).astype(np.uint8), int((fs != fs[0]).any(-1).sum((1, 2)).max()), m


_, _, m0 = render(SCENES[0])
q = m0.vis.quality
print(f'default: offsamples={q.offsamples} shadowsize={q.shadowsize} lights={m0.nlight} '
      f'castshadow={m0.light_castshadow.tolist()} shadowclip={m0.vis.map.shadowclip} shadowscale={m0.vis.map.shadowscale}')
variants = [('default', {}, None)]
variants += [(f'shadowsize={s}', dict(shadowsize=s), None) for s in (1024, 2048, 8192)]
variants += [(f'offsamples={s}', dict(offsamples=s), None) for s in (0, 2, 8)]
for i in range(m0.nlight):
    if m0.light_castshadow[i]:
        c = m0.light_castshadow.copy(); c[i] = 0
        variants.append((f'light{i} no shadow', {}, c))

a = ev.make_agent('goal-fwd', str(ev.DEFAULT_CHECKPOINT), str(ev.DEFAULT_WORLD_MODEL), dict(candidates=16, tau=.25))
base = None
for name, quality, cast in variants:
    out = [render(s, quality, cast) for s in SCENES]
    with torch.no_grad():
        z = a._encode(np.stack([o[0] for o in out]))
    if base is None:
        base = z
    dz = (z-base).norm(dim=1).cpu().numpy()
    print(f'{name:22s} jitter max px {max(o[1] for o in out):3d}   shift mean {dz.mean():.3f} max {dz.max():.3f}', flush=True)
