"""Closed-loop evaluation of the latent policy and goal-conditioned planner.

Usage:
    python -m assignment.training.planning.evaluate --run-name test --candidates 32
"""
import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = PROJECT_ROOT / 'checkpoints/stack-baseline/df-smwm-c1-sigma04.pt'
DEFAULT_WORLD_MODEL = PROJECT_ROOT / 'checkpoints/stack-baseline/smwm-c3.pt'
DEFAULT_GOALS = PROJECT_ROOT / 'checkpoints/stack-baseline/goals-every80.npz'

_worker = {}
_goals = {}


def code_version():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                               cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ('-dirty' if dirty else '')


def init_worker(counter, gpus):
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
    key = (kind, checkpoint, world_model, json.dumps(config, sort_keys=True))
    if key not in _worker:
        _worker.clear()
        from assignment.training.planning.agent import GoalPlanningAgent, LatentPolicyAgent
        kwargs = dict(config)
        if world_model:
            kwargs.setdefault('world_model', world_model)
        if kind == 'df':
            _worker[key] = LatentPolicyAgent(checkpoint, 'cuda', **kwargs)
        elif kind == 'goal':
            _worker[key] = GoalPlanningAgent(checkpoint, 'cuda', **kwargs)
        else:
            raise ValueError(kind)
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


def run_episode(job):
    kind, checkpoint, world_model, config, seed, task_kwargs, resolution, video, goals, sample_seed = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    agent = make_agent(kind, checkpoint, world_model, config)
    episode_seed = seed + 1_000_000 * sample_seed
    goal_frames = None
    if kind == 'goal':
        goal_frames, init_frame = scene_goal_frames(goals, seed)
        agent.reset(goal_frames, init_frame, episode_seed)
    else:
        agent.reset(episode_seed)
    task = TaskConfig(**task_kwargs)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = resolution
    max_placed, first_placement, ground, info, success = 0, None, 0, {}, False
    touched = lifted = 0
    stage_steps = []
    frames, start, agent_s = [], time.time(), 0.
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            t0 = time.time()
            block = agent.step(frame)
            agent_s += time.time() - t0
            if video:
                frames.append(frame if goal_frames is None else
                              np.concatenate([frame, goal_frames[min(agent.index, len(goal_frames) - 1)]], axis=0))
        _, _, terminated, truncated, info = env.step(block[step % STRIDE])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step + 1)
        ground += info['ground']
        row = env.env.history[-1]
        touched += bool((row_hand_parts(row)[0] >= 2).any())
        lifted += bool((row_lifted(row) & ~env.members).any())
        if info['placed'] > max_placed and first_placement is None:
            first_placement = step + 1
        max_placed = max(max_placed, info['placed'])
        if terminated or truncated:
            success = bool(info['success'])
            break
    env.close()
    if video:
        from assignment.training.data.recording import write_video
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        write_video(Path(video), [f[None] for f in frames], STRIDE)
    goal_info = dict(goal_index=agent.index, goals=len(goal_frames)) if kind == 'goal' else {}
    return dict(scene_seed=seed, success=success, steps=step + 1, max_placed=int(max_placed), **goal_info,
                final_count=int(info.get('count', 0)), first_placement_step=first_placement,
                ground_falls=int(ground), grasp_steps=int(touched), lifted_steps=int(lifted),
                stage_steps=stage_steps, agent_s=round(agent_s, 1), seconds=round(time.time() - start, 1))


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
        mean_steps_success=(float(np.mean([r['steps'] for r in results if r['success']]))
                            if any(r['success'] for r in results) else None),
        ground_fall_episodes=sum(r['ground_falls'] > 0 for r in results) / n,
    )


def build_agent_config(args):
    """Build agent kwargs from CLI args, including only params relevant to the kind."""
    config = {}
    if args.kind == 'goal':
        config['candidates'] = args.candidates
        config['tau'] = args.tau
    if args.generate is not None:
        config['generate'] = args.generate
    config['execute'] = args.execute
    config['n_steps'] = args.n_steps
    return config


def write_detail(out_dir, per_seed_results):
    with open(out_dir / 'detail.txt', 'w') as f:
        multi = len(per_seed_results) > 1
        if multi:
            f.write(f'{"scene_seed":>12}  {"sample_seed":>11}  {"max_placed":>10}\n')
            f.write(f'{"-" * 12}  {"-" * 11}  {"-" * 10}\n')
            for ss, results in per_seed_results.items():
                for r in results:
                    f.write(f'{r["scene_seed"]:>12}  {ss:>11}  {r["max_placed"]:>10}\n')
        else:
            f.write(f'{"scene_seed":>12}  {"max_placed":>10}\n')
            f.write(f'{"-" * 12}  {"-" * 10}\n')
            for results in per_seed_results.values():
                for r in results:
                    f.write(f'{r["scene_seed"]:>12}  {r["max_placed"]:>10}\n')


def write_result(out_dir, seed_summaries, overall_summary, target, sample_seeds):
    header = f'{"seed":>6}  {"episodes":>8}  {">=1":>6}  {">=2":>6}  {">=3":>6}  {"4":>6}  {"Grasp":>6}  {"mean_box":>8}'
    sep = '-' * len(header)
    with open(out_dir / 'result.txt', 'w') as f:
        f.write(header + '\n')
        f.write(sep + '\n')
        for ss, summ in zip(sample_seeds, seed_summaries):
            r = summ['reached']
            f.write(f'{ss:>6}  {summ["episodes"]:>8}  '
                    f'{r["placed>=1"]:>6.3f}  '
                    f'{r["placed>=2"]:>6.3f}  '
                    f'{r["placed>=3"]:>6.3f}  '
                    f'{r[f"placed>={target}"]:>6.3f}  '
                    f'{summ["grasped"]:>6.3f}  '
                    f'{summ["mean_max_placed"]:>8.3f}\n')
        if len(sample_seeds) > 1:
            r = overall_summary['reached']
            f.write(sep + '\n')
            f.write(f'{"all":>6}  {overall_summary["episodes"]:>8}  '
                    f'{r["placed>=1"]:>6.3f}  '
                    f'{r["placed>=2"]:>6.3f}  '
                    f'{r["placed>=3"]:>6.3f}  '
                    f'{r[f"placed>={target}"]:>6.3f}  '
                    f'{overall_summary["grasped"]:>6.3f}  '
                    f'{overall_summary["mean_max_placed"]:>8.3f}\n')


def main():
    p = argparse.ArgumentParser(description='Closed-loop evaluation of the goal-conditioned planner.')
    p.add_argument('--run-name', required=True, help='Name for this evaluation run')

    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument('--world-model', type=Path, default=DEFAULT_WORLD_MODEL)
    p.add_argument('--goals', type=Path, default=DEFAULT_GOALS)

    p.add_argument('--kind', choices=('df', 'goal'), default='goal')
    p.add_argument('--candidates', type=int, default=16, help='Candidate chunks per replanning step (goal kind)')
    p.add_argument('--execute', type=int, default=1, help='Blocks to execute per replanning step')
    p.add_argument('--generate', type=int, default=None, help='Blocks to generate per candidate (default: policy horizon)')
    p.add_argument('--n-steps', type=int, default=10, help='Diffusion sampling steps')
    p.add_argument('--tau', type=float, default=0.25, help='Goal advancement threshold (goal kind)')

    p.add_argument('--seed', type=int, nargs='+', default=[0], help='Sample seed(s)')
    p.add_argument('--episodes', type=int, default=100, help='Number of scenes')
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--split', default='val')
    p.add_argument('--target-count', type=int, default=4)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)

    p.add_argument('--videos', type=int, default=10, help='Number of episodes to record')
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=8)

    args = p.parse_args()
    if args.kind == 'goal' and not args.goals.exists():
        p.error(f'--goals path does not exist: {args.goals}')

    out_dir = PROJECT_ROOT / 'planning_eval' / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save run config (future-proof: any new argparse arg is captured automatically)
    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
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
    goals_path = str(args.goals) if args.kind == 'goal' else None

    ctx = mp.get_context('spawn')
    gpus = [int(g) for g in args.gpus.split(',')]

    per_seed_results = {}
    seed_summaries = []

    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(ctx.Value('i', 0), gpus)) as pool:
        for si, sample_seed in enumerate(args.seed):
            video_dir = out_dir / 'video'
            record_video = (si == 0)
            jobs = [(args.kind, str(args.checkpoint), wm, agent_config, s, task, args.resolution,
                     str(video_dir / f'scene_{s}.mp4') if (record_video and i in video_indices) else None,
                     goals_path, sample_seed)
                    for i, s in enumerate(seeds)]
            t0 = time.time()
            results = list(pool.map(run_episode, jobs))
            wall_s = round(time.time() - t0, 1)

            per_seed_results[sample_seed] = results
            summ = summarize(results, args.target_count)
            seed_summaries.append(summ)

            print(f'seed={sample_seed}  episodes={summ["episodes"]}  '
                  f'>=1={summ["reached"]["placed>=1"]:.3f}  '
                  f'>=2={summ["reached"]["placed>=2"]:.3f}  '
                  f'>=3={summ["reached"]["placed>=3"]:.3f}  '
                  f'4={summ["reached"][f"placed>={args.target_count}"]:.3f}  '
                  f'Grasp={summ["grasped"]:.3f}  '
                  f'mean_box={summ["mean_max_placed"]:.3f}  '
                  f'wall={wall_s}s', flush=True)

    all_results = [r for results in per_seed_results.values() for r in results]
    overall = summarize(all_results, args.target_count)

    write_detail(out_dir, per_seed_results)
    write_result(out_dir, seed_summaries, overall, args.target_count, args.seed)

    report = dict(
        commit=code_version(), kind=args.kind, config=agent_config,
        seeds=[seeds[0], seeds[-1]], task=task,
        summary=overall, seed_summaries=seed_summaries,
        episodes=all_results,
    )
    (out_dir / 'report.json').write_text(json.dumps(report, indent=1))

    print(f'\nResults saved to {out_dir}')


if __name__ == '__main__':
    main()
