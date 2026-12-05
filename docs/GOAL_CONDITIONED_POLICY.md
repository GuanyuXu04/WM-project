# Goal-Conditioned Policy and Failure-Injected Data

Branch `keyframe-subgoals`. This document follows `KEYFRAME_SUBGOAL_GENERATOR.md`.

## 1. Why

Every planner on the frozen course policy lands at 1.88–1.96 mean boxes:
- `e9-goal-fwd` and keyframe v1/v2/v2-10t with `min`/`fwd` scoring are statistically tied;
- `kf-v2-fwd-hold` is worse (−0.12).

The per-block logs say why.

- **Stuck phase.** 55–60% of every unfinished episode comes after its last placement. In that phase an episode makes
  about 2 grasp attempts; about 1.1 of them fail, and of the ~0.6 lifts almost all are dropped. Fixed subgoals (e9)
  and reactive ones (kf) behave the same.
- **The world model is optimistic about grasps the policy can't execute.** Take blocks where the generator asks for
  "box grasped, about to lift" and the world model predicts that a candidate gets there. The box is actually held
  within 5 s:
  - 86% of the time before any failure;
  - 33% of the time in the stuck phase.
- **Root cause.** The course policy was trained on BC episodes with action noise σ ≤ 0.04, which contain few failures
  and recoveries.
- **Failure-injection placement.** The scripted failure interventions (weak grip, early release, offset) were
  hard-coded to the 2nd placement. These are also the dominant real failure modes.

**Main line.** Goal-conditioned policy (goal dropout, classifier-free guidance) trained with failure-injected data.
The design is a 2×2 so that the effect of the goal alone stays measurable:

| | no goal | goal (dropout 0.3) |
|---|---|---|
| **course BC data** (σ ≤ 0.04, the original recipe) | course checkpoint; `p-base` (optional retrain) | `p-goal` |
| **BC + failure data** (clean labels, intervened attempts masked) | `p-goal-fail`, unconditioned | `p-goal-fail` |

## 2. What changed

**Failure injection at any placement.**
- `cube_pick/varied_boxes.py`: `VariedBoxController(target_placement=2)`. The default is unchanged, so existing
  episodes are identical.
- New mode `miss_grasp`: the hand descends 1.5–3 cm beside the box.
- Condition syntax `nominal@weak_grip:3+recover`; `:any` draws the placement (1–4) per episode.

**Clean labels.** `subgoal/policy_targets.py` writes three files next to a latent dataset; `render_encode` now does
this automatically.
- `clean_actions.npy`: the controller's `policy_actions`, i.e. DART-style labels on perturbed states.
- `action_mask.npy`: the whole intervened attempt is masked (from its `clear` to the next `clear`), so the policy learns
  the recovery, not the injected failure.
- `post_failure.npy`

**Goal-conditioned policy** (`training/policy.py`).
- `PolicyConfig.goal_dim` (0 = the original model; old checkpoints load and sample bit for bit).
- One goal token holds the z-scored goal latent, or a learned null token.
- `velocity`/`sample(goal=, guidance=)` implement classifier-free guidance.

**Trainer** (`training/train_policy_gc.py`).
- Sources: the course BC data with the original recipe, plus render_encode datasets.
- Hindsight goals: the latent Δ ~ U{1..24} blocks ahead in the same episode, dropped with p = 0.3.
- Every run shares the normalization of the course policy.

**Planners.**
- `--kind goal-fwd` is the e9 planner, ported from `vec-eval` (`02e88ae`). A lockstep test against the original code
  showed 0 mismatches over 718 planned blocks.
- Agent config keys:
  - `"policy_goal": true` conditions the policy on the active subgoal: g_m for goal/goal-fwd, the generator's g1 for
    keyframe.
  - `"guidance": w` sets the guidance weight.
  - `"candidates": 1` turns selection off (goal-following alone).

**Readable logs.**
- `assignment/training/trainlog.py` produces `OUT/train.log`, `OUT/tb/{train,val}` (TensorBoard: train and val overlay)
  and `OUT/curves.png`.
- Used by `train_policy_gc` and `subgoal/train_generator`. The generator trainer also gained `--data A B --weights` and
  `--init` for finetuning.

**`subgoal/failure_table.py`.**
- First-failure counts by boxes already placed, for datasets and eval runs.
- For eval runs, recovery after the first failure, by boxes placed when it happened: the share whose tower later gets
  higher, and the mean height gained. The tower height comes from block logs when the run has them.

**`train_generator --init G --eval-only --data D --out DIR`.** The held-out metrics of an existing generator on another
dataset, without training.

## 3. Commands

All commands run from the repo root with the `cis6280` env (`PY=~/miniconda3/envs/cis6280/bin/python`).

### Setup
```bash
~/miniconda3/envs/cis6280/bin/pip install tensorboard
~/miniconda3/envs/cis6280/bin/hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "derived/*"
ls dataset/derived/jepa-cache-4cube-20k dataset/derived/latents-smwm-c3   # index.json actions.f32 | latents.json latents.f16
```

### Data
Failure batch A covers the three real failure modes plus `miss_grasp` at all placements.
- ~1.6k train scenes × 4 conditions ≈ 6.4k episodes, ~75 min on 16 CPU workers, physics only.
- `render_encode` (one GPU/EGL process, ~45 min) also writes the policy labels.

```bash
$PY -m assignment.training.data.collect --out dataset/keyframes/fail-allpos --source scripted --split train \
  --start-seed 210000 --scenes 2000 --no-render --validate 0.02 --workers 16 \
  --conditions 'nominal@weak_grip:any+recover' 'nominal@early_release:any+recover' \
    'nominal@offset:any+recover' 'nominal@miss_grasp:any+recover'
$PY -m assignment.training.subgoal.render_encode --data dataset/keyframes/fail-allpos --out dataset/keyframes/fail-allpos-latents
$PY -m assignment.training.subgoal.add_touch --data dataset/keyframes/fail-allpos-latents
$PY -m assignment.training.subgoal.policy_targets --data dataset/keyframes/scripted-train-latents   # old set, ~2 s
$PY -m assignment.training.subgoal.failure_table dataset/keyframes/fail-allpos kf-v2-min-900 --by-condition
```

### Policy training
Each run is 200k steps (the original recipe), about 5.3 h at ~10 it/s on the RTX 5080 laptop. Watch the curves with
`tensorboard --logdir checkpoints/policy`.

```bash
$PY -m assignment.training.training.train_policy_gc --out checkpoints/policy/p-goal \
  --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3
$PY -m assignment.training.training.train_policy_gc --out checkpoints/policy/p-goal-fail \
  --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3 \
  --kf-data dataset/keyframes/scripted-train-latents dataset/keyframes/fail-allpos-latents \
  --bc-weight 0.5 --kf-weights 0.2 0.3
# optional control for retraining variance:
$PY -m assignment.training.training.train_policy_gc --out checkpoints/policy/p-base --goal-dim 0 \
  --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3
```

What to read in the curves:
- `loss` train vs val: the gap shows over- or under-fitting.
- `loss_cond_*` vs `loss_uncond_*`: whether the goal is used.
- `mse_all_*_post`: post-failure frames.

### Evaluation
Screen at 300 scenes × seed 0 (~20 min each), paired with `compare`. Confirm winners with `--sample-seeds 0 2 3`.

```bash
GOALS=dataset/goals/scripted-val300-every80/goals.npz; WM=checkpoints/stack-baseline/smwm-c3.pt
EV="$PY -m assignment.training.planning.evaluate"
# port check: should match e9 (1.91) within noise
$EV checkpoints/stack-baseline/df-smwm-c1-sigma04.pt --world-model $WM --kind goal-fwd --goals $GOALS \
  --scenes 300 --sample-seeds 0 --configs '{"candidates":16,"generate":16,"execute":1}' --run-name gfwd-old-300
# one policy P (p-goal, then p-goal-fail): unconditioned / conditioned / guidance 2 / no selection
P=checkpoints/policy/p-goal/policy.pt; N=pgoal
$EV $P --world-model $WM --kind goal-fwd --goals $GOALS --scenes 300 --sample-seeds 0 \
  --configs '{"candidates":16,"generate":16,"execute":1}' --run-name gfwd-$N-uncond-300
$EV $P --world-model $WM --kind goal-fwd --goals $GOALS --scenes 300 --sample-seeds 0 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' --run-name gfwd-$N-cond-300
$EV $P --world-model $WM --kind goal-fwd --goals $GOALS --scenes 300 --sample-seeds 0 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true,"guidance":2.0}' --run-name gfwd-$N-cond-w2-300
$EV $P --world-model $WM --kind goal-fwd --goals $GOALS --scenes 300 --sample-seeds 0 \
  --configs '{"candidates":1,"generate":16,"execute":1,"policy_goal":true}' --run-name gfwd-$N-cond-c1-300
# policy alone, no planning, no goal (proc engine)
$EV $P --world-model $WM --kind df --scenes 300 --sample-seeds 0 --workers 8 \
  --configs '{"generate":16,"execute":1}' --run-name df-$N-300
$PY -m assignment.training.planning.compare gfwd-old-300 gfwd-$N-uncond-300 gfwd-$N-cond-300 gfwd-$N-cond-w2-300 gfwd-$N-cond-c1-300
```
For the old policy's no-planning row, run the `df` command with the course checkpoint (`--run-name df-old-300`).

### Generator v3: test H2 (secondary)
H2: the generator saw failures only at placement 2 (1 box placed), so it gives bad subgoals after failures elsewhere.
v3 uses the v2 recipe (`failed_weight` 0.5, same types, heads, steps and seed); only the data changes. The eval is
identical to `kf-v2-min-900` (old policy, 300 val scenes × sample seeds 0 2 3, `score: min`).

**H2 predictions.**
- **Offline.** v2 is worse on post-failure frames of `fail-allpos` (failures at placements 1–4) than on its own val
  set (`type_acc_post` 0.979).
- **Online.** v3 recovers more often after a first failure at 0, 2 or 3 boxes placed, relative to 1 placed, and has
  fewer wrong subgoals after a failure.
- **Baseline already against H2.** In `kf-v2-min-900`, v2 does *not* recover better at its trained placement:

  | first failure at | episodes | placed again | height gained |
  |---|---|---|---|
  | 1 placed | 266 | 18% | 0.15 |
  | 2 placed | 181 | 23% | 0.08 |
  | 3 placed | 59 | 24% | 0.12 |

```bash
# 1. offline, ~10 s: v2 on the new failures (val scenes of fail-allpos); compare type_acc_post with 0.979
$PY -m assignment.training.subgoal.train_generator --init checkpoints/keyframe/generator-v2/generator.pt --eval-only \
  --data dataset/keyframes/fail-allpos-latents --out checkpoints/keyframe/generator-v2/eval-fail-allpos
# 2. train v3, ~20 min alone (17 it/s); curves: tensorboard --logdir checkpoints/keyframe --port 6007
$PY -m assignment.training.subgoal.train_generator --out checkpoints/keyframe/generator-v3 \
  --data dataset/keyframes/scripted-train-latents dataset/keyframes/fail-allpos-latents --weights 1 1 \
  --steps 20000 --heads 2 --drop mid_transport mid_return --exclude shuffled_order
# 3. offline, v3 on the same two val sets as v2
$PY -m assignment.training.subgoal.train_generator --init checkpoints/keyframe/generator-v3/generator.pt --eval-only \
  --data dataset/keyframes/fail-allpos-latents --out checkpoints/keyframe/generator-v3/eval-fail-allpos
$PY -m assignment.training.subgoal.train_generator --init checkpoints/keyframe/generator-v3/generator.pt --eval-only \
  --data dataset/keyframes/scripted-train-latents --exclude shuffled_order --out checkpoints/keyframe/generator-v3/eval-scripted
# 4. warning bank, ~1 min (same reference data as v2's bank, so warning rates compare)
$PY -m assignment.training.subgoal.bank --data dataset/keyframes/scripted-train-latents \
  --generator checkpoints/keyframe/generator-v3/generator.pt
# 5. online, ~70 min alone: identical to kf-v2-min-900 except the generator
$EV checkpoints/stack-baseline/df-smwm-c1-sigma04.pt --world-model $WM --kind keyframe \
  --generator checkpoints/keyframe/generator-v3/generator.pt --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"score":"min"}' --run-name kf-v3-min-900
# 6. analysis (seconds)
$PY -m assignment.training.planning.compare kf-v2-min-900 kf-v3-min-900
$PY -m assignment.training.subgoal.failure_table kf-v2-min-900 kf-v3-min-900
$PY -m assignment.training.subgoal.analyze_blocks planning_eval/kf-v2-min-900 planning_eval/kf-v3-min-900
```

Notes:
- `type_acc*` and `retrieval` compare directly between v2 and v3.
- `gap*` are in units of each generator's own `gap2` (printed in `train.log`; v2: 39.6), so compare them only if the two
  are close.
- `score: min` does not depend on `gap2`; `fwd` does (through `fwd_bonus`), which is why `min` is the primary H2 run.

With a goal-conditioned policy, add `"policy_goal":true`; the policy is then conditioned on the generator's g1.

## 4. Results

| run | mean ± SE | Δ vs ref (paired 95% CI) |
|---|---|---|
| | | |
