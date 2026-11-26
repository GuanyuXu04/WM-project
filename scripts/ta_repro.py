"""Reproduce the run-to-run nondeterminism with the UNMODIFIED course repository.

    python scripts/ta_repro.py [--ta-repo ~/Documents/cis6280-final-project] [--scenes 8]

Only the course code is imported/run (cwd = the course repo, nothing in it is written or changed);
this file just drives it.
  Part 1  StackTaskEnv from the course repo: reset scene, render the SAME physics state 20 times.
  Part 2  the official evaluator (README Stage 5, "Row 2" command), run twice with identical
          arguments on the same scenes and seed; per-episode results compared.
"""
import argparse, json, os, subprocess, sys, textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--ta-repo', type=Path, default=Path.home()/'Documents/cis6280-final-project')
p.add_argument('--scenes', type=int, default=8)
p.add_argument('--workers', type=int, default=8)
p.add_argument('--policy', type=Path, default=HERE/'checkpoints/stack-baseline/df-smwm-c1-sigma04.pt')
p.add_argument('--world-model', type=Path, default=HERE/'checkpoints/stack-baseline/smwm-c3.pt')
p.add_argument('--goals', type=Path, default=HERE/'dataset/goals/scripted-val300-every80/goals.npz')
p.add_argument('--out', type=Path, default=HERE/'planning_eval/ta-repro')
args = p.parse_args()
ta = args.ta_repo.resolve()
env = dict(os.environ, MUJOCO_GL='egl', PYTHONPATH=str(ta))
print('course repo:', ta, '| commit', subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ta, capture_output=True, text=True).stdout.strip(),
      '| modified files:', subprocess.run(['git', 'status', '--short'], cwd=ta, capture_output=True, text=True).stdout.split() or 'none')

print('\n== Part 1: render the same state 20x (course repo StackTaskEnv) ==', flush=True)
render = textwrap.dedent('''
    import hashlib, numpy as np, assignment, cube_pick
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    print('imports from', assignment.__file__.rsplit('/assignment', 1)[0])
    for seed in range(100035, 100043):
        env = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), seed)
        env.reset(('init', seed)); env.env.resolution = 128
        fs = np.stack([np.concatenate(list(env.env.render()), axis=1) for _ in range(20)]).astype(int)
        n = len({hashlib.md5(f.tobytes()).hexdigest() for f in fs})
        d = (fs != fs[0]).any(-1).sum((1, 2))
        print(f'scene {seed}: {n:2d} distinct frames out of 20 renders of one state; '
              f'pixels differing from render #1: max {d.max()}, max |diff| {np.abs(fs-fs[0]).max()}')
        env.close()
''')
subprocess.run([sys.executable, '-c', render], cwd=ta, env=env, check=True)

print('\n== Part 2: official evaluator, identical command run twice ==', flush=True)
runs = []
for r in (1, 2):
    out = args.out/f'run{r}'
    cmd = [sys.executable, '-m', 'assignment.training.planning.evaluate', str(args.policy),
           '--world-model', str(args.world_model), '--kind', 'goal', '--goals', str(args.goals),
           '--scenes', str(args.scenes), '--target-count', '4', '--horizon', '1795', '--sample-seeds', '0',
           '--configs', '{"candidates":16,"generate":16,"execute":1,"tau":0.25}',
           '--workers', str(args.workers), '--out-dir', str(out)]
    if r == 1:
        print('$ cd', ta, '&& python', ' '.join(c if ' ' not in c and '{' not in c else f"'{c}'" for c in cmd[1:]))
    subprocess.run(cmd, cwd=ta, env=env, check=True)
    runs.append(json.loads(next(out.glob('*.json')).read_text())['episodes'])

keys = ('max_placed', 'final_count', 'first_placement_step', 'grasp_steps', 'lifted_steps', 'goal_index')
print(f'\n{"scene":>7s}  ' + '  '.join(f'{k:>22s}' for k in keys))
same = 0
for a, b in zip(*runs):
    assert a['scene_seed'] == b['scene_seed']
    eq = all(a[k] == b[k] for k in keys)
    same += eq
    print(f'{a["scene_seed"]:>7d}  ' + '  '.join(f'{str(a[k])+" vs "+str(b[k]):>22s}' for k in keys) + ('' if eq else '   <- differs'))
m = [sum(e['max_placed'] for e in r)/len(r) for r in runs]
print(f'\n{same}/{len(runs[0])} episodes identical; mean boxes run1 {m[0]:.3f} vs run2 {m[1]:.3f}')
