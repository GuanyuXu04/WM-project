"""Privileged counterfactual-oracle subgoals for closed-loop evaluation (diagnostic upper bound, not deployable).

During a vec-engine evaluation (evaluate.py --oracle-goals), each env worker periodically snapshots its live
MuJoCo state, runs the RRST counterfactual oracle (rrst_data.run_oracle_from_snapshot) from it in a second,
physics-only copy of the scene, and renders the oracle's phase-aligned subgoal states with the episode's own
renderer. The planning process encodes those frames and either replaces the remaining subgoals with them
('apply': what a perfect RRST would produce) or only logs how far the planner's current subgoals are from
them ('log': the test-time error of a learned RRST).

The oracle aligns its rollout to the scene's nominal scripted reference (rrst_data.run_nominal_reference),
which must be the same rollout that produced the evaluation's goals.npz subgoals. The references are computed
once per goals file and cached next to it (oracle_refs.pkl), with a check that their subgoal steps match.
"""
import os
from pathlib import Path
import pickle
import time

import numpy as np

REF_CACHE = 'oracle_refs.pkl'


def _ref_job(seed):
    """Spawned helper: nominal reference of one scene, physics only (no GL context)."""
    os.environ['RRST_SIM_WORKER'] = '1'
    os.environ['MUJOCO_GL'] = 'disable'
    from assignment.training.planning import rrst_data as R
    te = R._scene_env(seed)
    try:
        out = R.run_nominal_reference(te, seed)
    finally:
        te.close()
    return seed, (None if out is None else out['ref'])


def load_or_build_refs(goals_path, seeds, workers=8):
    """Path of the reference cache for `seeds` (built or extended as needed, next to goals_path).

    A seed whose reference does not reproduce the goals file's subgoal steps is stored as None (the oracle is
    then disabled for that scene and its queries are logged as 'no_ref')."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    goals_path = Path(goals_path)
    cache = goals_path.parent / REF_CACHE
    refs = {}
    if cache.exists():
        with open(cache, 'rb') as f:
            data = pickle.load(f)
        if data.get('goals_mtime') == goals_path.stat().st_mtime:
            refs = data['refs']
    with np.load(goals_path) as f:
        row = {int(s): i for i, s in enumerate(f['seeds'].tolist())}
        sub_steps, sub_count = f['sub_steps'], f['sub_count']
    todo = [int(s) for s in seeds if int(s) not in refs]
    if todo:
        t0 = time.time()
        print(f'oracle: computing nominal references for {len(todo)} scenes ({workers} processes)...', flush=True)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as pool:
            for seed, ref in pool.map(_ref_job, todo):
                i = row[seed]
                want = sub_steps[i, :sub_count[i]].tolist()
                if ref is None or ref['sub_steps'] != want:
                    print(f'  [warn] scene {seed}: nominal reference does not match {goals_path.name}; '
                          f'oracle disabled for it', flush=True)
                    ref = None
                refs[seed] = ref
        tmp = cache.with_suffix('.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(dict(goals_mtime=goals_path.stat().st_mtime, refs=refs), f)
        os.replace(tmp, cache)
        print(f'oracle: references ready in {time.time() - t0:.0f}s -> {cache}', flush=True)
    missing = sum(refs.get(int(s)) is None for s in seeds)
    if missing:
        print(f'oracle: {missing}/{len(seeds)} scenes have no usable reference', flush=True)
    return cache


class OracleWorker:
    """Lives in a vec-engine env worker next to the episode's EpisodeEnv."""

    def __init__(self, refs_path):
        with open(refs_path, 'rb') as f:
            self.refs = pickle.load(f)['refs']
        self.seed = self.ref = self.te = None

    def start(self, seed):
        self.close()
        self.seed, self.ref = int(seed), self.refs.get(int(seed))
        if self.ref is not None:
            from assignment.training.planning import rrst_data as R
            self.te = R._scene_env(self.seed)  # physics only: never rendered, so no second GL context
            R._restart(self.te, self.seed, 1795)  # builds the scene model (StackTaskEnv.env is None until reset)

    def query(self, task_env):
        """Oracle subgoals from task_env's current state. The live episode is left exactly as it was."""
        import mujoco
        from assignment.training.planning import rrst_data as R
        if self.te is None:
            return dict(ok=False, reason='no_ref', seconds=0.0)
        t0 = time.time()
        env = task_env.env
        snap = dict(mj_state=R._get_mj_state(env), targets=env.targets.copy(), history=list(env.history))
        res = R.run_oracle_from_snapshot(self.te, self.seed, snap, self.ref)
        if res is None:
            return dict(ok=False, reason=self._why_failed(snap), seconds=time.time() - t0)
        js = sorted(res['states_by_j'])
        try:
            frames = R.render_states(env, np.stack([res['states_by_j'][j] for j in js]))
        finally:
            # render_states moved the live scene through the oracle states; put it back (integration state +
            # derived quantities), so the episode continues bit-identically.
            mujoco.mj_setState(env.model, env.data, snap['mj_state'], mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(env.model, env.data)
        return dict(ok=True, j=np.asarray(js, np.int64), frames=frames, k_start=int(res['k_start']),
                    held_start=bool(res['held_start']), m_star=int(res['m_star']),
                    oracle_steps=int(res['oracle_steps']), seconds=time.time() - t0)

    def _why_failed(self, snap):
        """Coarse reason a query returned no subgoals (the oracle rollout itself does not report one)."""
        from assignment.training.planning import rrst_data as R
        from assignment.training.planning.rrst_layout import NUM_STAGES
        row = snap['history'][-1]
        if (row['object_ground_contacts'] > 0).any():
            return 'box_on_floor'      # can never be a tower member again: 4 boxes out of reach
        R._set_mj_state(self.te.env, snap['mj_state'], snap['targets'], 0, snap['history'])
        oracle, k_start, _ = R.make_counterfactual_oracle(self.te, self.seed)
        if oracle is None:
            return 'no_oracle'          # the scripted oracle cannot take over from this state
        if k_start >= NUM_STAGES:
            return 'already_done'
        return 'rollout_failed'         # gave up, dropped a box to the floor, or no 4th box in time

    def close(self):
        if self.te is not None:
            self.te.close()
        self.te = None
