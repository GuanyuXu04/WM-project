# Keyframe Subgoal Generator

Branch `keyframe-subgoals`, cut from course-start commit `9540172`.

The course planner (`GoalPlanningAgent`) follows subgoal images taken every 80 steps from a scripted
run of the same scene. Those subgoals are fixed in time, skip grasp and release, and can't react when
a box slips or the tower falls. This branch replaces them with a network that looks at the current
camera latent and predicts the **next keyframe** of a pick-and-place cycle. The planner then scores the
policy's candidate chunks against that predicted keyframe and re-predicts it every 0.5 s.

## 1. Keyframes

A keyframe is the moment right before the scripted controller switches phase ("about to …"), plus two
midpoints. They come from the per-step phase labels the recorder already stores
(`phases[t] = "object_i/<phase>"`), so the controller itself is unchanged
(`assignment/training/subgoal/labels.py`).

| # | Type | Meaning | Taken at |
|---|---|---|---|
| 0 | `pre_descend` | hand above a box, about to descend | first step of `descend` |
| 1 | `pre_close` | fingers around the box, about to close | first step of `close` |
| 2 | `pre_lift` | box grasped, about to lift | first step of `lift` |
| 3 | `pre_transport` | box lifted, about to carry it | first step of `transport` |
| 4 | `mid_transport` | halfway carrying the box to the tower | box has covered half its xy travel |
| 5 | `pre_lower` | box above the tower, about to lower it | first step of `lower` |
| 6 | `pre_release` | box on the tower, about to let go | first step of `release` |
| 7 | `pre_retreat` | box released, about to raise the hand | first step of `retreat` |
| 8 | `pre_return` | hand raised, about to head to the next box | first step of `settle` after `retreat` or `failed_grasp` |
| 9 | `mid_return` | halfway back to the next box | hand has covered half its xy travel |

Midpoints are skipped when the hand or box travels less than 5 cm, as when a recovery approach starts
right above the box. Failures need no special rule. A slip or drop leads to `failed_grasp`, then
`pre_return`, then the controller's recovery approach, then `pre_descend` above the box **at its new
position**. Every keyframe carries two flags: `POST_FAILURE` (at or after the episode's first failure)
and `FAILED_ATTEMPT` (part of an attempt that ends in failure; half weight in training).

For a block frame at observation `5k`, the training target is the next keyframe strictly after it, plus
`tau`, the number of blocks until it.

## 2. Data

**Collection: the course's scripted controller, physics only.** The command below covers about 400
train-split scenes in 8 conditions, 3,216 episodes, ~70 min on 16 CPU workers:

```bash
python -m assignment.training.data.collect --out dataset/keyframes/scripted-train --source scripted \
  --split train --start-seed 200000 --scenes 500 --no-render --validate 0.02 --workers 16 \
  --conditions 'nominal+recover' 'nominal+recover+vary' 'iid:0.02-0.08+recover' 'nominal@weak_grip+recover' \
    'nominal@early_release+recover' 'nominal@offset+recover' 'nominal+recover+sweep' \
    'nominal@shuffled_order+recover+vary'
```

The failure modes are the course's (`VariedBoxController`, `ScriptedStackPolicy`). Perturbations act
only through actuator commands, so every slip, drop and collapse is real physics, and `+recover`
re-plans with privileged state.

| Condition | With recovery | With failed grasp | 4-box success |
|---|---|---|---|
| `nominal+recover` | 3% | 2% | 96% |
| `iid:0.02-0.08+recover` | 37% | 36% | 76% |
| `nominal+recover+vary` | 55% | 51% | 41% |
| `@shuffled_order+recover+vary` | 54% | 52% | 51% |
| `@weak_grip+recover` | 100% | 100% | 87% |
| `@early_release+recover` | 90% | 13% | 82% |
| `@offset+recover` | 97% | 33% | 60% |
| `+recover+sweep` | 100% | 96% | 0% |

The failure events these episodes contain occur at about the same rates as in the learned planner's
own episodes (drops 53% vs 53%, collapses 16% vs 13%). Their *contexts* are narrower, though: the
targeted interventions hit placement #2 only, and after a failure the scripted controller always
recovers the same way.

**Latent dataset: one process, one GPU.** It re-renders the 128 px frame at every block boundary and
at every keyframe from the saved simulator states, encodes them with the frozen world-model encoder,
and stores latents only (2.8 GB instead of ~60 GB of frames). Run time is ~25 min:

```bash
python -m assignment.training.subgoal.render_encode --data dataset/keyframes/scripted-train \
  --out dataset/keyframes/scripted-train-latents
python -m assignment.training.subgoal.add_touch --data dataset/keyframes/scripted-train-latents
```

That gives 1.08 M block frames and 141.7 k keyframes. The 36 held-out scenes (`labels.gen_split`)
are used for every offline metric. The dataset also stores physical readout targets for each frame
and keyframe: hand point, 25 joints, held box and its position, and contact.

**Playback videos** (`subgoal/playback.py`) show each recorded episode with its keyframes, re-rendered
at 384 px with plain-language text. They are for checking the labels.

## 3. What the latent encodes

These measurements shaped the design:

- **Consecutive keyframe distances**, in units of the median keyframe gap:

  | Transition | Distance | Blocks apart |
  |---|---|---|
  | close the fingers (`pre_close` → `pre_lift`) | 1.27 | 5.0 |
  | open the fingers (`pre_release` → `pre_retreat`) | 1.50 | 6.0 |
  | `pre_transport` → `mid_transport` | 0.43 | 5.6 |
  | `mid_transport` → `pre_lower` | 0.53 | 8.8 |
  | `mid_return` → `pre_descend` | 0.48 | 4.4 |
  | lowering onto the tower (`pre_lower` → `pre_release`) | 0.64 | 10.0 |

  Finger state is the most strongly encoded change, and the transport midpoints are the closest pairs.
- **Physical content is precise** (readout on held-out-scene keyframes): hand point 0.4 cm median
  error (0.9 cm at the 90th percentile), finger joints 0.008 rad, holding 99.4% correct, touching
  98.6% correct.
- **Appearance is barely encoded.** A decoder recovers hand pose and box layout but not table or box
  colours. Comparing latents across scenes therefore says little about the scene itself.

## 4. Generator

`assignment/training/subgoal/generator.py`, `train_generator.py`:

```
input   last 3 block latents (3 × 192), normalized
trunk   Linear 576→1024, 4 residual MLP blocks (LayerNorm, 1024→2048→1024, SiLU, dropout 0.1)
head 1  type (10-way) → goal = z_now + MLP(trunk + type embedding) · z_std ; τ (log blocks) ; box id (aux)
head 2  (--heads 2) the keyframe after next: type2, goal2 (conditioned on type1 + type2), τ2
```

- **Classify, then regress.** The goal is conditioned on the predicted type (the true type in
  training), so it doesn't average two neighbouring keyframes near a phase boundary.
- **Loss.** Cross-entropy for the types, squared latent error normalized by the median keyframe gap²,
  MSE on log(1+τ). Targets from failed attempts get half weight. `--exclude shuffled_order` drops the
  episodes whose box order is random.
- **`--drop TYPES`** removes keyframe types by relabeling: frames then target the next kept keyframe.
  No new data is needed.

v1 (all 10 types, one head, 20 k steps, ~15 min) on held-out scenes:

| Metric | Value |
|---|---|
| Type accuracy | 97.3% (96.5% after failures; weakest: `pre_descend` 93%) |
| Goal error | median 0.004 of a keyframe gap² (0.30 for "stay put"); 90th pct 0.04 |
| Retrieval (closer to the true next keyframe than to its neighbours) | 97.5% |
| Type flicker | 2% of blocks |

## 5. Planner

`KeyframePlanningAgent` (`assignment/training/planning/agent.py`). Every block it:
1. encodes the frame;
2. predicts the next keyframe g1 (and g2 with a two-head generator);
3. samples 16 policy chunks of 16 blocks, rolls them out in the world model, and scores them;
4. executes the first block of the best candidate.

| `score` | Candidate score |
|---|---|
| `min` | min over the 16 imagined steps of ‖ẑ − g1‖² |
| `final` | ‖ẑ₁₆ − g1‖² (the course's endpoint score) |
| `tau` | ‖ẑ − g1‖² at the generator's predicted arrival step |
| `fwd` | as in `goal-fwd`: min over steps ≥ `fwd_start` and over {g1, g2}, minus `fwd_bonus` for g2, so moving through g1 towards g2 beats hovering at g1 |

`hold_weight` > 0 adds `hold_weight · ‖c(ẑ) − c(g)‖²`, where `c` is the readout's
[touching, holding] probability. Candidates must then reach the subgoal's contact state: fingers
closed *around* the box, not next to it. This is `goal-fwd`'s holding-probe idea.

**Warnings** (`subgoal/bank.py`, a reference built from held-out scripted frames) fire when:
- the scene is unlike any training frame,
- the subgoal is unlike any real keyframe,
- the subgoal is unusually far from the current state, or
- the phase confidence is low.

Each threshold is the 99th percentile (1st for confidence) on held-out scripted frames.

## 6. Evaluation

`assignment/training/planning/evaluate.py`, ported from the `rrst` branch's batched engine. One GPU
process plans 16 episodes at once in CUDA-graphed batches; 16 CPU workers step and render the
simulators. Full benchmark speed: ~63 min for 300 scenes × 3 seeds with the every-80 planner, ~72 min
for the keyframe planner. The one-env batched engine reproduces the per-episode engine bit for bit
with `--msaa 2`. At the default 4× multisampling, EGL re-renders identical states with ±1-pixel
jitter, so no two runs are bit-identical.

Each run directory (`--run-name NAME` → `planning_eval/NAME`) contains:
- `report.json` and `result.txt`, rewritten after every episode. `result.txt` has, per seed:
  ≥1/≥2/≥3/4, grasp, success, mean max placed ± SE and 95% CI, mean final placed, event counts,
  and the keyframe warning rates.
- `run_config.json`
- `video/scene_<seed>.mp4`

The same numbers are printed at the end of the run. Compare runs with
`python -m assignment.training.planning.compare REF RUN …`.

**Video layout.** The camera views carry no text.
- **NOW:** live front|side view, with a dot at the subgoal's grasp point.
- **SUBGOAL:** *this* scene re-rendered with the hand (and a held box) placed where the readout of
  the generated subgoal puts it. Nothing but the subgoal's physical content can change.
- **Right panel:** the subgoal in words, the next one after it, warnings, planner scores, and the
  decoder's images of the current latent and the subgoal (generic colours).
- **Strip:** subgoal type per block.

An earlier version showed the closest real keyframe image from *other* scenes. Since the latent barely
encodes appearance, that image jumped between scenes and was removed.

## 7. Results so far

First 100 validation scenes, sample seed 0, same policy and world model:

| Planner | Subgoals | Scoring | Mean boxes | ≥2 | ≥3 | 4 |
|---|---|---|---|---|---|---|
| Course baseline | fixed every-80 | endpoint | 1.34 | 41% | 8% | 1% |
| Keyframe v1 (`kf-v1`) | generated, 10 types | `min`, one subgoal | 1.70 | 53% | 24% | 7% |
| goal-fwd (`e9-goal-fwd-c16-300`) | fixed every-80 | 2-subgoal window + bonus + holding probe | **2.02** | 65% | 33% | 13% |

Paired over the same 100 episodes, `kf-v1` is 0.32 boxes worse than `goal-fwd` (95% CI −0.61 to
−0.03). Warnings fired on 35% of blocks; 25% of blocks had an unfamiliar scene.

Where it fails (per-block logs and videos):
- **Missed grasps, repeated.** The hand closes next to the box, not around it; the world model still
  scores that as reaching "box grasped". The generator correctly answers "raise the hand, retry".
- **Tipped-over boxes.** The generator keeps asking for "grasped, about to lift". Nothing gives up on a
  box: the generator sees only 3 frames, while the scripted controller moves on after 2 retries.

## 8. Next runs

Each run isolates one change. Evaluations use the first 100 validation scenes, seed 0, ~9 min each.

1. **Readout** (needed for the subgoal view and the contact term, ~1 min):
   `python -m assignment.training.subgoal.readout --data dataset/keyframes/scripted-train-latents --out checkpoints/keyframe/readout`
2. **Generator v2.** Drop the two transport midpoints (the closest keyframe pairs, and the
   "transportation" keyframes) and add the second head (~17 min). Then build its bank:
   `python -m assignment.training.subgoal.train_generator --data dataset/keyframes/scripted-train-latents --out checkpoints/keyframe/generator-v2 --steps 20000 --heads 2 --drop mid_transport mid_return --exclude shuffled_order`
   `python -m assignment.training.subgoal.bank --data dataset/keyframes/scripted-train-latents --generator checkpoints/keyframe/generator-v2/generator.pt`
3. **Run A: `kf-v2-min-100`** (v2, `min`, one subgoal) vs `kf-v1`: does removing the midpoints help?
4. **Run B: `kf-v2-fwd-100`** (v2, `fwd`) vs A: does forward scoring over two keyframes help?
5. **Run C: `kf-v2-fwd-hold-100`** (v2, `fwd`, `hold_weight` 1.0) vs B: does the contact/holding term
   fix the missed grasps?
6. **Full benchmark** of the best configuration, 300 scenes × seeds 0 2 3 (~75 min), against `goal-fwd`
   (1.91).

If C still trails `goal-fwd`, the subgoals are not the bottleneck: the planner is choosing among 16
goal-blind policy samples. The goal-conditioned policy is then the next step.

## 9. File map

| File | Role |
|---|---|
| `assignment/training/subgoal/labels.py` | keyframe labeler, generator train/val split |
| `assignment/training/subgoal/render_encode.py` | latent dataset builder (+ keyframe galleries) |
| `assignment/training/subgoal/add_touch.py` | contact labels for the readout |
| `assignment/training/subgoal/playback.py` | playback videos of recorded episodes |
| `assignment/training/subgoal/probe.py` | learnability probes |
| `assignment/training/subgoal/generator.py`, `train_generator.py` | generator model and training |
| `assignment/training/subgoal/readout.py` | latent → hand/joints/holding/contact readout |
| `assignment/training/subgoal/decoder.py` | latent → image decoder (from `rrst`, visualization only) |
| `assignment/training/subgoal/bank.py` | warning thresholds |
| `assignment/training/planning/agent.py` | `KeyframePlanningAgent`; observe/choose/act split, shared integrator |
| `assignment/training/planning/vec.py` | batched evaluation engine |
| `assignment/training/planning/evaluate.py` | evaluator, run outputs, videos |
| `assignment/training/planning/diag.py` | high-res renderer, text panels |
| `assignment/training/planning/compare.py` | run comparison with error bars (from `rrst`) |
| `tests/test_keyframes.py` | labeler tests |
