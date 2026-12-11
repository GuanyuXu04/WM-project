# MEMO: goal-conditioned policy + closed-loop subgoals (branch `keyframe-subgoals`)

This is the lab notebook for this line of work. **Update it after every run, result or decision.**
- Runbooks: `docs/GOAL_CONDITIONED_POLICY.md` (the policies), `docs/CLOSED_LOOP_SUBGOALS.md` (rule subgoals, DAgger data,
  simplified generator; written as the code lands), `docs/KEYFRAME_SUBGOAL_GENERATOR.md` (legacy generators v1/v2).
- Last updated: 2026-12-10 22:45 EST (O8: v3.1 keeps the level, idling −80%; C2a (v3.1) started by the user; training code being written; F24). **G0 fails the decisions, and the frame-averaged metrics hid it (F14). The
  biggest decision, the next box by mass, is barely encoded in the frozen latent (F15).**
  - Decision accuracy (does the predicted latent pick the right (type, box) label of its episode?) on val: 92% of
    all frames, but 81.5% at the first block after a label switch, and 69–73% when the next box is chosen among
    two boxes of the same height. Train reaches 99.9% while val stays flat from step 3000: memorization.
  - The latent barely carries what that choice needs (F15, probes on z). Box colour: linear 59%, MLP 83%. Edge:
    MLP 55% (chance 36%). Mass order within a height pair: 60–68% (chance 51%). Pixels show colour; the frozen
    192-d world-model latent mostly does not. So from z, the mass-ordered choice is close to label noise.
    (F14's first reading, "a learning failure", was wrong; the user's challenge.)
  - The err1 median and reached_frac track the ~90% easy frames ("keep heading where the hand already heads") and
    kept improving while the decisions did not.
  - Closed loop on the 100 tuning episodes: 1.83 max / 1.44 final / 0%, against R2d's 3.62 / 3.35 / 56%.
  - G0-c1 (context 1) done: val decision accuracy 90.5%, switch 80.3% (G0: 92.1%, 81.5%).
- 2026-12-07 21:30 EST: G0 (F12, F13) does not generalize beyond lookup; the final model memorizes the tail.
- Earlier (16:40 EST): two lines start in parallel (§5 "Two parallel lines", decided by the user
  2026-12-07 ≈ 16:00 EST): **G** = the subgoal generator G0 (g1 only, R2d config, MLP + L2) trained on
  rule-driven rollouts of train scenes, scored against the rule oracle R2d (3.62 max / 3.35 final on the tuning
  set); **F** = a 2× faster free-space expert (scripted K = 2) → new teacher → new BC data → p-goal-fast2.
  Code and smoke tests are done (uncommitted). G-C0a, G-T0 and G-E0t are done; line F has not started.

Conventions:
- **Dates and times** are absolute (EST).
- **Commands** are written out one by one, each with a comment saying what it does.
- **Run commands** from the repo root, after setting `PY=~/miniconda3/envs/cis6280/bin/python`.
- The user runs every collection, training and evaluation; Claude only smoke-tests and writes the commands here.

## 0. Evaluation setup

- **Task.** 4 boxes, horizon 1795 steps (one control step = 0.1 s; one block = 5 control steps).
- **Benchmark.** Val scenes from 100000, first 300 scenes × sample seeds 0 2 3 = **900 episodes**.
  "-100" runs use the first 100 scenes, seed 0.
- **Metrics.** Mean max boxes placed (main). Secondary: `--metric final_count` (boxes still stacked at the end) and
  `--metric success` (all 4 stacked at the end); max placed counts the peak, so it misses a tower knocked down later.
  Every comparison goes through `python -m assignment.training.planning.compare REF RUN`, which pairs episodes by
  (scene, seed).
- **Fixed parts.** World model `checkpoints/stack-baseline/smwm-c3.pt`. Planner `candidates 16, generate 16, execute 1`.
- **Run time.** One 900-episode run takes ~64–68 min with the GPU to itself (vec engine, 16 envs).
- **Noise floor.** Two runs of the same system differ by up to ~0.1 (max) and ~0.12 (final), beyond one run's paired
  CI: 2 of 12 replicate tests came out "resolved" (finding F2). Treat differences below ~0.1 box as unresolved.
- **A 100-episode screen is one noisy draw** (±0.27 paired CI) and is biased upward when picked for looking best
  (F2). Decide on 900 episodes; use 100-episode runs for debugging only.

## 1. Current state (2026-12-05, the user's analysis)

1. **The main gain is the goal-conditioned policy p-goal following the course's every-80 subgoals** (goal-fwd,
   16 candidates).
   - N2 `gfwd-pgoal-cond-900`: 3.012 max / 2.354 final / 32.2% success.
   - N2r `gfwd-pgoal-cond-900-repro` (replicate, 2026-12-05 12:31 → 13:36 EST): 3.072 / 2.374 / 34.3%.
     N2r − N2: max +0.060 [−0.02, +0.14], final +0.020 [−0.09, +0.13], success +2.1 pp [−2, +6]: a tie.
   - Pooled p-goal ≈ **3.04 max / 2.36 final / 33% success**, vs 1.91 for the course policy with the same subgoals
     (e9): about **+1.1 boxes** (F1).
2. **Adding failure-recovery data to policy training brings no significant gain** (p-goal-fail, p-goal-fail-clean;
   F4). p-goal-fail is worse because of `scripted-train`'s placement-specific conditions; without them
   (p-goal-fail-clean) it ties p-goal. **From now on p-goal is the default policy.**
3. **The remaining failures come from the static subgoals being open loop.** The every-80 frames are a fixed plan; once
   an earlier action error changes the state, later subgoals are stale, and the stale subgoal then drives the
   behaviour. The user's observations (videos of N2r, confirmed in the block logs):
   - `planning_eval/gfwd-pgoal-cond-900-repro/video/scene_100057.mp4`, 0:59: the orange box (box 3) slips out of the
     hand during transport (step 585). The subgoal shows it on the tower, but it lies at a random place on the table,
     so the state can never match any later subgoal. The goal index still moves on (7 → 9 at step 600, 11 at step
     925 when another box is picked up), and the policy's samples are of little use. The policy cannot be expected to
     recover from such a state on its own.
   - `planning_eval/gfwd-pgoal-cond-900-repro/video/scene_100072.mp4`, 1:01: the blue box (box 0) is placed slightly
     crooked (step 625). The latent never gets within the switching threshold of that subgoal, so the index stays
     at 7; after releasing the box the hand descends again to chase "place the blue box" and pushes the tower over
     (step 950–980). At 2:41 the purple box (box 1) has been guided above the tower, but the subgoal again fails to
     switch for the same reason, the hand releases early (step 1700, index 11 → 12) and the box falls onto the tower.
   - The user checked further videos: the failures are mostly an earlier action error that invalidates the later
     subgoals, after which the stale subgoals push the behaviour the wrong way.
   - Quantified over N2 (F6): before the first failure 88% of empty-hand blocks have a subgoal consistent with the
     state; after it, 17%. With the typical post-drop mismatch the hand lifts a box within 200 steps 6% of the time,
     vs 66% for the same subgoal before any failure.
4. **A state-aware subgoal generator is meant to fix exactly this.** It predicts, from the current state, the two
   most likely next subgoals, every block. Ideally this
   - removes the effect of earlier errors on later subgoals: execution becomes closed loop;
   - removes the dependence on privileged scripted subgoals: fully autonomous decisions.
5. **But the current generator (v2) erases the goal policy's gain** (p-goal + v2: 1.96, vs 3.0 with every-80; F5).
   The user's suspected causes:
   1. **Train/deploy distribution mismatch.** v2 was trained only on the scripted controller's own trajectories;
      even the injected failures sat only at placement 2.
   2. **A muddled loss.** The network also predicts several unneeded outputs (type, time-to-go, box id); the weights
      between the loss terms were set arbitrarily and never ablated.
   3. (Uncertain) **Clear overfitting / memorization** (val loss 4–6× train), yet it was used for evaluation as is.
   4. (Uncertain) **Too little expressiveness**: at a subgoal switch two nearly identical states map to completely
      different subgoals, so an MLP may output their mean.
6. **Next (decided by the user, 2026-12-05): simplified network + DAgger** (§5).
   - The network predicts only the next two subgoal latents, trained with a clean L2 loss and no loss weights.
   - Training data come from p-goal guided by hand-set subgoals: rules rewritten from the scripted controller,
     including its failure handling. They pick short boxes before tall ones, take several keyframes during grasp
     and place, and detect failures efficiently from privileged simulator state (most importantly a box slipping out
     of the hand → a temporary recovery subgoal to re-grasp it; a tower collapse after placing box 2/3 → re-grasp the
     fallen boxes and rebuild). The rules must be tuned until p-goal performs well with them: that sets the ceiling
     of what the generator can gain.
   - Broad scene coverage, at the scale of the policy's training data.

## 2. Models and data

### Policies
| policy | path | data | goal |
|---|---|---|---|
| course ("base") | `checkpoints/stack-baseline/df-smwm-c1-sigma04.pt` | course BC σ ≤ 0.04 | none |
| **p-goal (default)** | `checkpoints/policy/p-goal/policy.pt` | course BC, original recipe | hindsight Δ ~ U{1..24} blocks, dropout 0.3 |
| p-goal-fail | `checkpoints/policy/p-goal-fail/policy.pt` | BC 0.5 + scripted-train 0.2 + fail-allpos 0.3, clean labels, intervened attempts masked | same |
| p-goal-fail-clean | `checkpoints/policy/p-goal-fail-clean/policy.pt` | as p-goal-fail, minus `scripted-train`'s `early_release+`, `offset+`, `weak_grip+`, `sweep` (keeps 1,608 of 3,216 episodes) | same |

- **Shared recipe.** 39.6 M parameters (dim 512, depth 8, context 1, horizon 16 blocks), batch 1024, lr 3e-4, 200k steps,
  EMA 0.999, seed 0; normalization from the course checkpoint. The course policy has the same data and architecture as
  p-goal; only the goal input and its 0.3 dropout differ. Training takes 5.5–6 h.
- **Training results** (val, EMA, step 200k). Sampled action MSE, goal vs null token, all 16 blocks:

  | policy | val `loss_bc` | BC frames | `fail-allpos` post-failure frames |
  |---|---|---|---|
  | p-goal | 0.2356 | 0.235 vs 0.273 (−14%) | |
  | p-goal-fail | 0.2386 | 0.246 vs 0.284 (−13%) | 0.149 vs 0.195 (−24%) |
  | p-goal-fail-clean | 0.2381 | 0.246 vs 0.285 (−14%) | 0.159 vs 0.208 (−24%) |

  No overfitting (p-goal train 0.2326 vs val 0.2356). The goal is informative, after failures as much as on BC.

### Datasets
| name | content | notes |
|---|---|---|
| course BC (`dataset/derived/jepa-cache-4cube-20k` + `latents-smwm-c3`) | privileged MLP teacher (DART) rollouts, σ ≤ 0.04: 3.24 M train anchors (scenes 400000–419999) | teacher ≈ 3.16 boxes, 50.5% full stack |
| `scripted-train(-latents)` | scripted controller, 402 scenes (200000+) × 8 conditions = 3,216 episodes, 1.08 M block frames, 141.7 k keyframes | targeted failures only at placement 2, `sweep` at 3 |
| `fail-allpos(-latents)` | 1,593 scenes (210000+) × 4 modes (`weak_grip` / `early_release` / `offset` / `miss_grasp` at any placement, +recover) = 6,372 episodes, 2.16 M frames | 4-box success 43–83% by mode |

- The scripted datasets store the full integration state per step, so any recorded state can be restored.
- Seed ranges in use: val 100000+, `scripted-train` 200000–200498, `fail-allpos` 210000–211999, BC 400000–419999.
  Reserved for §5: rule tuning set 220000+, DAgger round 0 230000+, later rounds 240000+ (all train split).

### Legacy generators v1 / v2 (`checkpoints/keyframe/`)
- **What they are.** Trained on `scripted-train-latents` only (20k steps, `--exclude shuffled_order`, `failed_weight`
  0.5). Input: the last 3 block latents. Trunk: residual MLP (34.6 M parameters in v2). Outputs: keyframe type
  (classify, then regress the goal latent conditioned on the type), log time-to-go, box id; v2 adds a second head for
  the keyframe after next and drops the two midpoint types (8 types).
  Loss: CE(type) + 0.2 CE(box) + 0.5 (log τ̂ − log(1+τ))² + ‖ĝ − g‖²/gap2 (gap2 = 39.6, the median squared distance
  between consecutive keyframes), per head.
- **Held-out scripted scenes look excellent**: v2 type accuracy 97.9%, goal error median 0.0032 gap units, reached
  96.3%, retrieval 98.5%; the same on `fail-allpos` val, which it never saw (type accuracy after failures 97.6%).
  These metrics stopped improving after ~6k of 20k steps.
- **But the model memorizes.** Final train vs val loss (dropout off, 65,536 frames each):

  | gen | goal train / val | type CE train / val | box CE train / val | total train / val |
  |---|---|---|---|---|
  | v1 | 0.0072 / 0.0295 (×4.1) | 0.010 / 0.167 (×16) | 0.0014 / 0.318 | 0.018 / 0.505 (×29) |
  | v2 | 0.0058 / 0.0247 (×4.3) | 0.018 / 0.109 (×6.2) | 0.0025 / 0.279 | 0.049 / 0.549 (×11) |
  | v2-10t | 0.0072 / 0.0291 (×4.0) | 0.010 / 0.170 (×17) | 0.0030 / 0.263 | 0.046 / 0.691 (×15) |

  Figure: `checkpoints/keyframe/generator-v2/diagnostics-2026-12-05.png`.
- **The planner consumes only the goal latent** (with `min` scoring; `fwd` also uses goal2). Type, τ and box id only
  shape the shared trunk.

## 3. Results

Max = mean max boxes placed; final = boxes still stacked at the end; success = 4 stacked at the end. Δ is paired
against the reference named; a verdict needs the CI to exclude 0. Runs are under `planning_eval/`.

| # | run | when (EST) | policy | subgoals, scoring | n | max | final | success | Δ max [95% CI] | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | `e9-goal-fwd-c16-300` | 2026-11-26 | course | every-80, goal-fwd | 900 | 1.910 | 1.536 | 7.3% | ref | |
| ref | `e9-goal-fwd-c16-300-repro` | 2026-11-26 | course | same | 900 | 1.944 | 1.540 | 6.7% | +0.034 [−0.05, +0.12] | tie |
| K11 | `kf-v2-min-900` | 2026-12-04 05:33 | course | v2, `min` | 900 | 1.956 | 1.540 | 8.0% | vs e9 +0.046 [−0.05, +0.14] | tie |
| K9 | `kf-v2-10t-min-900` | 2026-12-04 03:16 | course | v2-10t, `min` | 900 | 1.934 | 1.434 | 7.0% | vs e9 +0.024 [−0.08, +0.12] | tie |
| K10 | `kf-v2-10t-fwd-900` | 2026-12-04 04:24 | course | v2-10t, `fwd` | 900 | 1.903 | 1.506 | 7.0% | vs e9 −0.007 [−0.11, +0.09] | tie |
| K12 | `kf-v2-fwd-900` | 2026-12-04 06:40 | course | v2, `fwd` | 900 | 1.892 | 1.430 | 6.9% | vs e9 −0.018 [−0.12, +0.08] | tie |
| K13 | `kf-v1-min-900` | 2026-12-04 07:49 | course | v1, `min` | 900 | 1.878 | 1.449 | 8.4% | vs e9 −0.032 [−0.13, +0.07] | tie |
| K14 | `kf-v2-fwd-hold-900` | 2026-12-04 08:58 | course | v2, `fwd` + `hold_weight` 1 | 900 | 1.793 | 1.328 | 3.6% | vs e9 −0.117 [−0.21, −0.02] | worse |
| S6 | `gfwd-base-100` | 2026-12-04 23:52 | course | every-80, goal-fwd (current code) | 100 | 1.99 | 1.59 | 10% | vs e9 −0.03 [−0.29, +0.23] | tie (code OK) |
| S10 | `gfwd-pgoal-fail-uncond-100` | 2026-12-05 00:00 | p-goal-fail, null goal | every-80, goal-fwd | 100 | 1.91 | 1.46 | 7% | vs e9 −0.11 [−0.42, +0.20] | tie |
| S4 | `gfwd-pgoal-cond-100` | 2026-12-04 23:17 | p-goal | every-80, goal-fwd | 100 | 3.22 | 2.57 | 39% | vs e9 +1.20 [+0.89, +1.51] | better (a high draw) |
| S1 | `gfwd-pgoal-fail-cond-100` | 2026-12-04 23:09 | p-goal-fail | every-80, goal-fwd | 100 | 3.03 | 2.51 | 34% | vs e9 +1.01 [+0.70, +1.32] | better |
| N1 | `gfwd-pgoal-cond-c1-100` | 2026-12-05 07:53 | p-goal | every-80, goal-fwd, **1 candidate** | 100 | 2.68 | 2.08 | 23% | vs N2 on these episodes −0.31 [−0.57, −0.05] | worse |
| **N2** | `gfwd-pgoal-cond-900` | 2026-12-05 08:57 | **p-goal** | every-80, goal-fwd | 900 | **3.012** | **2.354** | **32.2%** | vs e9 +1.102 [+1.01, +1.20] | **better** |
| **N2r** | `gfwd-pgoal-cond-900-repro` | 2026-12-05 12:31 → 13:36 | **p-goal** | same (replicate of N2) | 900 | **3.072** | **2.374** | **34.3%** | vs N2 +0.060 [−0.02, +0.14] | tie (replicate) |
| N3 | `gfwd-pgoal-fail-cond-900` | 2026-12-05 10:03 | p-goal-fail | every-80, goal-fwd | 900 | 2.888 | 2.128 | 23.4% | vs N2 −0.124 [−0.21, −0.04] | worse |
| N4 | `gfwd-pgoal-fail-clean-cond-900` | 2026-12-05 07:49 | p-goal-fail-clean | every-80, goal-fwd | 900 | 2.950 | 2.352 | 29.9% | vs N2 −0.062 [−0.15, +0.02] | tie |
| N4r | `gfwd-pgoal-fail-clean-cond-900-repro` | 2026-12-05 10:56 → 12:02 | p-goal-fail-clean | same (replicate of N4) | 900 | 2.911 | 2.228 | 27.3% | vs N4 −0.039 [−0.12, +0.05] | tie (replicate) |
| S12 | `kf-v2-min-pgoal-100` | 2026-12-04 23:35 | p-goal | v2, `min` | 100 | 1.96 | 1.26 | 3% | vs S4 −1.26 [−1.54, −0.98] | worse |
| S3 | `kf-v2-min-pgoal-fail-100` | 2026-12-04 23:44 | p-goal-fail | v2, `min` | 100 | 1.85 | 1.18 | 5% | vs S1 −1.18 [−1.50, −0.86] | worse |
| N5 | `kf-v2-min-pgoal-fail-clean-100` | 2026-12-05 06:45 | p-goal-fail-clean | v2, `min` | 100 | 1.75 | 1.40 | 3% | vs K11 −0.18 [−0.47, +0.11] | tie |

Earlier 100-episode screens of the course policy with v1 / v2 / v2-10t (2026-12-03 → 12-04) all tied e9 or were
worse; they are superseded by the 900-episode rows above.

**Rule oracle tuning (R2), p-goal, train scenes from 220000, seed 0, 100 episodes, rules v1** (tipped boxes skipped).
g1 = the rule's next keyframe, g2 = the one after it (both from the same rule decision every block). `score`
says which of them the planner scores the 16 candidates against (`min`: g1 only; `fwd`: g1 and g2, with a bonus
for g2); `policy_goal_source` says which one conditions p-goal's goal input.

| # | run | when (EST) | subgoals → policy goal, scoring | max | final | success | Δ max vs R2-ref [95% CI] | Δ final vs R2-ref |
|---|---|---|---|---|---|---|---|---|
| R2-ref | `gfwd-pgoal-tune-100` | 2026-12-06 00:43 | every-80, goal-fwd | 3.00 | 2.38 | 33% | ref | ref |
| R2a | `rule-tune-100-min` | 2026-12-06 00:51 | rule g1 → g1, `min` | 3.58 | 3.44 | 63% | +0.58 [+0.34, +0.82] | +1.06 [+0.74, +1.38] |
| R2b | `rule-tune-100-fwd` | 2026-12-06 01:00 | rule g1 → g1, `fwd` | 3.39 | 3.22 | 44% | +0.39 [+0.17, +0.61] | +0.84 [+0.55, +1.13] |
| R2c | `rule-tune-100-g2` | 2026-12-07 00:18 | rule g2 → g2, `min` (scores g1) | 3.64 | 3.30 | 58% | +0.64 [+0.40, +0.88] | +0.92 [+0.59, +1.25] |

R2c − R2a: max +0.06 [−0.11, +0.23], final −0.14 [−0.39, +0.11] (tie). R2b − R2a: max −0.19 [−0.37, −0.01]
(p = 0.054). Paired on the same 100 episodes; a debugging-size draw (§0).

**Rules v2** (tipped boxes re-grasped, F8), same 100 tuning episodes; deltas are paired against the v1 run with the
same config.

| # | run | when (EST) | config | max | final | success | Δ max vs v1 [95% CI] | Δ final vs v1 | Δ success vs v1 |
|---|---|---|---|---|---|---|---|---|---|
| R2d | `rule2-tune-100-min` | 2026-12-07 00:47 | as R2a (`min`, policy on g1) | 3.62 | 3.35 | 56% | +0.04 [−0.11, +0.19] | −0.09 | −7 pp |
| R2e | `rule2-tune-100-g2` | 2026-12-07 00:56 | as R2c (`min`, policy on g2) | 3.61 | 3.33 | 62% | −0.03 [−0.20, +0.14] | +0.03 | +4 pp |

All ties. Rule events, totals over the 100 episodes:

| run | drop | grasp_fail | collapse | lost | tipped | stall |
|---|---|---|---|---|---|---|
| R2a v1, policy on g1 | 51 | 22 | 7 | 48 | – | 26 |
| R2c v1, policy on g2 | 47 | 31 | 31 | 68 | – | 30 |
| R2d v2, policy on g1 | 55 | 16 | 18 | 35 | 62 | 11 |
| R2e v2, policy on g2 | 64 | 37 | 17 | 45 | 64 | 11 |

**Generator G0** (line G, 2026-12-07; R2d config, p-goal, 16 candidates; F12):

| # | run | when (EST) | subgoals | n | max | final | success | Δ max vs R2d [95% CI] | Δ final vs R2d |
|---|---|---|---|---|---|---|---|---|---|
| C0a | `rule-c0-a` | 2026-12-07 16:45 → 20:41 | rule oracle (data collection), 3,000 train scenes 230000–233787, seed 0 | 3000 | 3.582 ± 0.012 | 3.312 | 60.5% | (other scenes) | |
| E0t | `subgoal-g0-tune-100` | 2026-12-07 21:00 | G0 (`checkpoints/subgoal/g0/best.pt`), tuning set | 100 | 1.83 | 1.44 | 0% | −1.79 [−1.99, −1.59] | −1.91 [−2.16, −1.66] |

E0t vs R2-ref (every-80): max −1.17 [−1.45, −0.89], final −0.94, success −33 pp. C0a confirms R2d on 30× the
episodes (3.58 vs 3.62).

**Rule variants without privileged choices** (2026-12-10, the user's runs; R2d config otherwise: p-goal, 16 candidates,
`min` scoring, policy goal g1, the 100 tuning episodes; only `--rule-bands` differs; F19):

| # | run | rule bands | keyframes per box | next box | max | final | success | Δ max vs R2d [95% CI] | Δ final vs R2d |
|---|---|---|---|---|---|---|---|---|---|
| R2d | `rule2-tune-100-min` | (defaults) | kf8: 8 | height, then −mass | 3.62 | 3.35 | 56% | ref | ref |
| O1 | `rule3-tune-100-nearest` | `order: nearest` | kf8: 8 | nearest, tie → −y | 2.40 | 2.09 | 16% | −1.22 [−1.46, −0.98] | worse |
| O2 | `rule3-tune-100-shortnear` | `order: short_nearest` | kf8: 8 | short first, then nearest | 3.66 | 3.41 | 58% | +0.04 [−0.11, +0.19] | +0.06 [−0.19, +0.31] |
| O3 | `rule3-tune-100-pp4` | `design: pp4, order: nearest` | 4 | nearest | 2.55 | 2.26 | 18% | −1.07 [−1.30, −0.84] | −1.09 |
| O4 | `rule3-tune-100-pp2` | `design: pp2, order: nearest` | 2 | nearest | 2.28 | 1.70 | 7% | −1.34 [−1.55, −1.13] | −1.65 |

| O5 | `rule3-tune-100-pp4-short` | `design: pp4, order: short_nearest` | 4 | short first, then nearest | 3.62 | 3.39 | 60% | vs O2 −0.04 [−0.22, +0.14] | vs O2 −0.02 [−0.29, +0.25] |
| O6 | `rule3-tune-100-pp2-short` | `design: pp2, order: short_nearest` | 2 | short first, then nearest | 2.89 | 2.22 | 21% | vs O2 −0.77 [−0.98, −0.56] | vs O2 −1.19 [−1.52, −0.86] |

| O7 | `rule4-tune-100-v3` | `order: short_nearest, switching: v3` | 8 | short first, then nearest | 3.66 | 3.26 | 59% | vs O2 +0.00 [−0.14, +0.14] | vs O2 −0.15 [−0.43, +0.13] |

| O8 | `rule4-tune-100-v31` | `order: short_nearest, switching: v3.1` | 8 | short first, then nearest | 3.64 | 3.37 | 62% | vs O2 +0.00 [−0.14, +0.14] | vs O2 −0.04 [−0.26, +0.18] |

O8 vs O7: max −0.02 [−0.16, +0.12]. Idle stretches (≥ 20 blocks, hand < 3 mm per block): O2 650 blocks, O7 594,
**O8 127** (pre_retreat 55, pre_close after a latent advance 27, reopen 23, pre_transport 22). v3.1 removes about
80% of the oracle's idling at the same task level. **Decision (the user, 2026-12-10 ≈ 22:45 EST; deadline
2026-12-11): collect C2a with v3.1 now, then train.**

O5 ties O2 on the task metric, but tall-box grasp failures per attempt double (0.16 vs 0.07; drops per lift 0.28 vs
0.23). O6 is clearly worse: grasp failures 0.29 / 0.41 (short / tall), 2.09 rule stalls per episode, 126
stretches stuck at the grasp keyframe. **The user's decision (2026-12-10): keep kf8, with order `short_nearest`
(O2).**

O3 and O4 change both the keyframes and the order. Against O1 (same order): O3 max +0.15 [−0.05, +0.35], final +0.17
[−0.10, +0.44]; O4 max −0.12 [−0.34, +0.10], final −0.39 [−0.69, −0.09].

**Goal policies with every-80 subgoals, 900 episodes, events per episode:**

| run | policy | max | final | success | max ≥ 4 | grasp failures | collapses | ground falls | episodes with no failure |
|---|---|---|---|---|---|---|---|---|---|
| N2 | p-goal | 3.012 | 2.354 | 32.2% | 40.6% | 0.69 | 0.36 | 0.067 | 29% |
| N2r | p-goal | 3.072 | 2.374 | 34.3% | 42.7% | 0.66 | 0.40 | 0.079 | 32% |
| N3 | p-goal-fail | 2.888 | 2.128 | 23.4% | 31.6% | 0.86 | 0.46 | 0.127 | 21% |
| N4 | p-goal-fail-clean | 2.950 | 2.352 | 29.9% | 37.3% | 0.69 | 0.29 | 0.042 | 26% |

"No failure" = no grasp_failure, drop, collapse or ground_fall event (`report.json` events).

## 4. Findings

**F1. Goal input → +1.1 boxes; no leakage** (2026-12-04 23:25 and 2026-12-05 12:30 EST).
- **Matched recipe.** Course policy and p-goal share data, architecture and training recipe; only the goal input
  differs.
- **Controls.** S6 (course policy, current code) ties e9, so the code and env do not inflate scores. S10 (p-goal-fail
  with the null goal) is back at baseline (1.91), so the gain comes from the goal input, not retraining. A p-goal
  null-goal run at 900 was never made.
- **No leakage.** Training and eval scenes don't overlap (§2 seed ranges). The policy sees only the active every-80
  subgoal (`_policy_goal` z-scores `goals[goal_index(z)]`), nothing privileged and nothing from its own future.
  e9 and every earlier planner used the same subgoal images for scoring, so only how they are used changed.
- **Candidates move toward the subgoal.** Goal-fwd scores of the 16 candidates at the first block (identical state):
  course policy best / median / worst 0.090 / 0.255 / 0.561; p-goal 0.040 / 0.088 / 0.19. Over all blocks the median
  is 0.016 (p-goal) vs 0.219 (course).
- **Closed loop.** Subgoal progress 0.89 vs 0.57 for e9. Median step of the k-th placement 301 / 645 / 1027 / 1444,
  vs 298 / 637 / 1024 / 1447 in the scripted reference run (e9: 308 / 676 / 1069 / 1506).
- **Where the gain comes from** (e9 → N2): grasp failures per attempt 0.30 → 0.15 (halved); drops per lift
  0.285 → 0.240; collapses per placement 0.107 → 0.132; recovery (places again after the first failure) 40% → 63%.
- **World-model selection adds ~0.3** (N1): with 1 candidate p-goal gets 2.68 vs 2.99 with 16 on the same episodes
  (−0.31 [−0.57, −0.05]), still +0.66 over e9. So roughly two thirds of the gain is the policy following the
  subgoals and one third is selection.

**F2. Replicates and screens.**
- p-goal on the same 100 episodes: 3.22 in its screen S4, 2.99 inside N2 (Δ −0.23 [−0.46, −0.00]). p-goal-fail:
  3.03 in S1, 2.97 inside N3. A screen picked for looking best is biased upward.
- Replicate pairs: e9 / e9-repro, N4 / N4r, N2 / N2r, S4 / N2, S1 / N3. N4r − N4 was resolved on final
  (−0.124 [−0.24, −0.01]); otherwise ties. CIs clustered by scene are only 0–12% wider than `compare`'s paired CI.
  The run-to-run spread (EGL jitter + policy sampling) is the real noise floor.

**F3. The course-policy era (2026-12-03 → 12-04), in short.**
- Every planner on the course policy plateaued at ~1.9 (generated subgoals v1/v2/v2-10t with `min`/`fwd` tie e9;
  `hold_weight` hurts).
- Drops are physical mid-carry slips (81–85% in transit), driven by box size: drop/lift 0.14–0.21 for 55 mm boxes,
  0.40–0.55 for 85 mm boxes. Failure data cannot add the missing grip sensing; at most it teaches recovery.

**F4. Failure-recovery data in the policy: no gain** (2026-12-05 10:40 and 12:30 EST).
- p-goal-fail vs p-goal (900): max −0.124 [−0.21, −0.04], final −0.227 [−0.34, −0.11], success −8.8 pp — worse.
- The deficit sits where `scripted-train`'s placement-specific conditions were injected: first failures at 1 box
  placed 166 vs 101 episodes; collapses 0.46 vs 0.36 per episode; ground falls 0.127 vs 0.067. `sweep` makes the
  carried box hit the tower and `offset` topples it.
- Without those conditions (p-goal-fail-clean) the policy ties p-goal: N4 −0.06 / −0.00 / −2.3 pp; pooled with N4r
  max −0.082 [−0.16, −0.01], final −0.064 [−0.16, +0.04] — at the replicate noise floor. Its event rates match
  p-goal's (grasp failures per attempt 0.149 vs 0.150; collapses per placement 0.108 vs 0.132), and recovery after a
  first failure is not better (60% vs 63%).
- Caveat: the failure-data arm also halves the BC exposure and mixes in a second expert.

**F5. Generator v2 erases the goal policy's gain: its subgoals are wrong on the policy's own states**
(2026-12-05 00:30 and 10:55–11:15 EST).
- p-goal + v2 1.96, p-goal-fail + v2 1.85, clean + v2 1.75 — a tie with the course policy + v2 (1.93 on those
  episodes), −1.2 against the same policies on every-80. As a scoring target v2 was as good as the every-80 frames;
  as a policy input it is far worse, because a goal policy executes whatever it is given.
- Share of blocks with a physically wrong subgoal (`analyze_blocks`, before / after the first failure): course + v2
  25% / 49%; p-goal + v2 23% / 48%. `goal_off_box` (a grasp-type subgoal whose hand is > 3 cm from every free box)
  18% / 43% for p-goal. 96% of p-goal + v2 episodes are stuck ≥ 10 blocks on a wrong subgoal somewhere.
- Recovery after a first failure at 0 / 1 boxes placed: p-goal + every-80 78% / 52%; p-goal + v2 56% / 27%.
- **The policy's states are off v2's training distribution.** The "unfamiliar scene" warning (nearest-scripted-frame
  distance above the held-out 99th percentile, so 1% by design) fires on 20% of p-goal + v2 blocks (12% before the
  first failure, 32% after); median novelty on the course policy's states is 8× the held-out median. It fires mostly
  with an empty hand between boxes (45% of `pre_descend` blocks), where the policy moves differently from the
  scripted controller.
- **Errors grow smoothly with novelty**, well below the warning limit (`goal_off_box` by novelty bin, `kf-v2-min-900`):

  | input novelty (nearest-frame distance / gap2) | share of blocks | `goal_off_box` |
  |---|---|---|
  | < 0.0031 | 4% | 8% |
  | 0.0031–0.0225 | 44% | 33% |
  | 0.0225–0.0605 | 28% | 70% |
  | 0.0605–0.12 | 14% | 85% |
  | 0.12–0.25 | 8% | 92% |
  | > 0.25 | 2% | 97% |

  A wrong subgoal → planning steers toward it → the state moves further from the data → more wrong subgoals.
- Offline, v2 also covers scripted failures at every placement (`fail-allpos` val, never trained on: type accuracy
  after failures 97.6%). So the shift that matters is the policy's own states, not which placement the scripted
  failures were at.

**F6. The open-loop every-80 subgoals are the remaining bottleneck with p-goal** (2026-12-05 ≈ 13:00 EST, N2;
the user's videos in §1 show the same mechanism).
- **End states of the 610 unfinished N2 episodes** (share of all 900): reached 4 then the 4th box fell 8.3%; a box on
  the floor 3.1%; the tower lost height and was not rebuilt 25.3%; stuck after a failure, never higher 30.4%
  (median 1,130 steps with only ~2.5 grasp attempts); no failure, too slow 0.6%. First failures are 70% drops.
- **After the first failure the subgoal no longer matches the state.** The goal index never goes back
  (`ForwardGoalAgent.goal_index` advances on latent distance < τ·gap and the holding probe); after a drop it stays
  on the carry frame. Relation of the active subgoal to the real state, empty-hand blocks:

  | relation | before / after the failure | lift ≤ 200 steps, before / after | tower higher ≤ 400 steps, before / after |
  |---|---|---|---|
  | consistent | 88% / 17% | 88% / 32% | 74% / 26% |
  | same tower, subgoal shows the box in hand | 10% / 29% | 66% / **6%** | 95% / **7%** |
  | subgoal tower 1 box taller | 2% / 38% | 60% / 39% | 89% / 17% |
  | subgoal tower 2+ boxes taller | 0% / 17% | – / 26% | – / 9% |

- Recovery (tower ever higher than at the first failure) by that relation 5 blocks after it: 46% / 36% / 19% / 3%.
- p-goal-fail-clean (N4, N4r) shows the same pattern, so failure data in the policy does not fix it.
- Caveat: correlational; severe failures both cause larger mismatches and are physically harder.

**F7. The rule oracle clearly beats every-80 on the tuning set** (R2, 2026-12-06 → 12-07; table in §3).
- Max +0.58 (`min`/g1) and +0.64 (policy on g2), final +0.9–1.1, success 58–63% vs 33%. `fwd` is the weakest
  rule variant. `min`/g1 and policy-on-g2 tie.
- R1 identity test passed (2026-12-06 00:19, `planning_eval/rules-check/`): on `nominal+recover`, type
  agreement 0.978, S1 g1 vs the recorded keyframe median 0.001 / p90 0.006 gap2.

**F8. With the rules, most unfinished episodes end with a tall box lying on its side on the table, skipped by the
rules** (2026-12-07 ≈ 00:30 EST; the user's observation from the R2c videos, confirmed in the block logs with
`subgoal.end_states`).
- Rules v1 treated a tipped box (tilt > 25°) as lost. Once every remaining box is placed or lost, the rule emits
  the terminal `done` (pre_return) and the hand idles until the end.

  | run | final < 4 | of which a tall box lies on the table | idle in `done` until the end | idle steps, median |
  |---|---|---|---|---|
  | R2a `min` | 37 | 25 (68%) | 25 | 290 |
  | R2b `fwd` | 55 | 44 (80%) | 43 | 390 |
  | R2c g2 | 42 | 33 (79%) | 33 | 370 |

- How those boxes tipped (rule events in the 10 blocks before they came to rest), R2a / R2b / R2c:
  slipped out of the hand 21 / 32 / 20, knocked over on the table 3 / 13 / 9, fell off the tower 4 / 5 / 6.
  About a third lie in or next to the goal zone.
- Median steps left when the box came to rest: 475–578; at least 400 steps left (about one pick-and-place cycle)
  in 16 of 28 / 32 of 50 / 20 of 35 cases.
- The every-80 reference has the same failure: 40 of its 67 unfinished episodes end with a tall box lying on the
  table.
- **A lying tall box can be grasped.** The scripted controller, grasping at the box centre with its normal
  profile, lifted a tall box laid on its side in 17 of 20 orientations (2 scenes × 2 roll axes × 5 yaws; the
  3 failures at 30–60° yaw in one scene). The scripted recovery in `scripted.py` already retries any box not
  on the floor.
- Side note: a few dropped cubes also stay flagged as tipped. Their AABB centre rests ~2.5 mm high (a few
  degrees of tilt) and the video shows them nearly flat; not resolved. Rules v2 re-grasps them too.

**F9. Unfinished episodes are failure-driven, and the main failure is how the policy grips tall boxes, which the
subgoals cannot fix** (2026-12-07 ≈ 01:15 EST; R2d / R2e block logs; prompted by the user's two video observations
in §6). Numbers are R2d / R2e unless marked. They come from one-off scripts over `blocks/*.jsonl` (not kept),
except `subgoal.end_states`.
- **Rules v2 works, but rarely.**
  - Idle in `done` went from 25 / 33 episodes (v1) to 2 / 2.
  - Of 62 / 64 tipped events, only 7 / 3 boxes were on the tower later.
  - With ≥ 350 steps left (R2d), the rule targeted a lying box 27 times; the policy lifted it 17 times and placed
    it 6 times.
  - Episodes ending with a tall box on its side: 24 / 25 (v1: 25 / 33). These boxes now come to rest late, with a
    median of 190–198 steps left.
  - Net: no gain in the mean (§3).
- **Classes of the 43 / 38 episodes with final < 4.**
  - By trajectory:
    - reached 4, then lost a box: 9 / 7;
    - no failure, ran out of time: 2 / 0. One of them, 220004, is a 209-step `pre_descend` stall with the hand
      hovering over the tower (z ≈ 0.21 m) and the best planner score ≈ 0.01;
    - a failure, never reached 4: 32 / 31. Of R2d's, 28 end at max 3; the first failure is at median step 898.
  - By severity:
    - no failure event: 3 / 0;
    - only minor failures (short-box drop or grasp failure): 4 / 4;
    - a major failure (tall-box drop or grasp failure, collapse, lost box): 36 / 34.
  - The first failure of an unfinished episode is a tall drop in 22 / 16 of them.
- **The time budget fits one failure-free run and nothing more (the user's reading is right).**
  - The failure-free episodes (46 / 48) reach 4 in 44 / 46 and 48 / 48.
  - Their 4th placement comes at median step 1498 / 1434 of 1795 (every-80 reference, clean: 1429). That leaves
    ≈ 300–360 steps of slack, about one pick-and-place cycle (scripted: 300–450 steps per box).
  - Before the first failure the policy is as fast as the scripted controller: the phase medians add up to 340 / 362
    steps per box, against 366 scripted.
  - A failure costs about one box:
    - after a tall drop, the tower grows again in only 55–60% of cases, median 366–445 steps later;
    - after a short drop, 82–100%, after ~350 steps;
    - after a tall grasp failure, 36–62%.
  - "Normal but too slow" in the videos is mostly an earlier minor failure that ate the slack. Truly slow without
    any failure: 2–3 of 100.
- **Policy goal g2 is faster but fails more grasps.**
  - On the 22 episodes clean in both runs, the 4th placement comes 52 steps earlier with g2, [−89, −16]. Placement
    medians: 300 / 635 / 1017 / 1437 with g2 vs 308 / 637 / 1047 / 1503 with g1.
  - Grasp failures rise with g2 in both pairs: 22 → 31 (v1) and 16 → 37 (v2). A likely cause: aiming at `pre_lift`
    while g1 is still `pre_close` closes the fingers before the hand is down.
- **The failure is the tall-box drop.**
  - Drops per lift: tall 0.27 / 0.30, short 0.08 / 0.10 (scripted nominal, tall: 0.02).
  - Among episodes with a failure, the first failure is a tall drop in 32 / 54 (R2d) and 26 / 52 (R2e).
  - Drops happen in `pre_lower` (34 / 25) and `pre_transport` (17 / 34), with the hand at z ≈ 0.27–0.28 m.
  - A tall box dropped from z ≥ 0.27 m ends on its side 75–80% of the time (55–62% below 0.20 m).
  - The drop rate does not clearly grow with tower height.
- **What predicts a drop (upright tall boxes): a sloppy grasp.**
  - Box-in-hand dy at the switch to `pre_lift`: top quartile (≥ 42 mm) drops 0.41–0.46 of the time, bottom
    quartile 0.02–0.04.
  - xy offset above vs below the median: 0.28–0.33 vs 0.06–0.09.
  - Closes started by the touch trigger (`closing`, 28% of tall closes) drop 0.27–0.28, against 0.16–0.17 for
    `at_grasp_pose`.
  - The misalignment is random: IQR 7–8 mm, the same on every table side and row.
  - Carry speed is not a factor. Dropped and placed carries have the same max box speed (0.035–0.036 m per block,
    the scripted transport cap of 0.005 m/step per axis with both axes saturated) and the same max acceleration.
- **But the offset is not the physical cause.**
  - The scripted controller, gripping a tall box with the same offsets, places every time with zero drops (6 seeds
    each):
    - x or y offsets of ±4 and ±8 mm, extra flexion 0 / 0.2 / 0.4;
    - z offsets from −8 to +8 mm.
  - Only z −12 mm (a shallower grasp) without extra flexion gave 4 of 6 grasp failures.
  - So the offset marks a poorly executed grasp (finger commands, timing), not a geometry a subgoal could correct.
  - Not yet measured: the policy's finger joint positions during the carry (the block logs don't store them).
- **And it is invisible in the latents.**
  - Shifting the synthesized `pre_close` / `pre_lift` wrist by 2 / 4 / 8 mm in x, y or z moves the latent by only
    0.006–0.02 gap2, and not monotonically. Open vs closed fingers moves it by 0.62.
  - A mm-level gate in the rules would lift the privileged oracle, but no generator could learn it from 128-px
    latents.
- **The policy's grip comes from its teacher.**
  - Course BC, 20,000 episodes: mean placed 1.69, 23% full stack. By noise level: σ < 0.02 gives 2.65 and 43%;
    σ ≥ 0.05 gives ≤ 0.51 and 0%. The noise-free teacher reaches ≈ 3.16 and 50.5%.
  - p-goal + rules (56–62% success) already beats its teacher.
  - The scripted controller grips far better: nominal+recover has 0.02 tall drops per lift and 386 / 402 full stacks.
  - p-goal-fail's scripted share (F4) did not lower drops. That is not a test of clean scripted grip: it mixed
    conditions with high drop rates (tall drops per lift: vary 0.45, sweep 0.51, iid 0.10) and halved the BC
    exposure.

**F10. Tall boxes drop when the policy closes the hand with too little squeeze, a quantity it cannot see; the
expert can move 2× faster in free space without losing precision** (2026-12-07 ≈ 01:50 EST).
- **How p-goal is trained** (checked in code; README Stage 1/3, `scripts/train_stack_bc.py`, `data/recording.py`):
  1. **Expert.** The scripted controller (privileged state) is distilled with DART into a privileged chunked-MLP
     teacher (chunk 10, execute 5): ≈ 3.16 boxes, 50.5% full stack.
  2. **Teacher rollouts.** 20,000 episodes, each with iid Gaussian noise of a fixed σ on the teacher's actions
     (σ = 0 in 10%, else log-uniform 0.005–0.2, in normalized action units). The cache stores the **executed
     (noisy) actions**, not the teacher's clean ones.
  3. **Visual student.** p-goal trains on the σ ≤ 0.04 episodes: 60% of them, median σ 0.012, 16% noise-free.
     - Input: the frozen smwm-c3 latent of the current front|side image (context 1). No proprioception, no
       action history.
     - Output: 16 future blocks of 25-dim delta actions on the commanded joint targets.
     - Goal: a hindsight future latent Δ ~ U{1..24} blocks ahead, dropout 0.3.
  - The course student alone (no goal, no planner) reaches 1.27 boxes; with the planner (e9) 1.91.
  - p-goal-fail's scripted share used clean DART-style labels (`policy_targets.py`), next to 50% course BC.
- **Squeeze (diagnostic run `fingers-tune-24-min`).** p-goal + rules (R2d config), 24 tuning scenes, new
  `--log-fingers`. Squeeze = commanded flexion target − flexion joint position, mean over the flexion joints, in rad.
  - Kept tall carries (n = 44): +0.071 at the start, +0.073 at the end, minimum +0.058. Dropped tall carries
    (n = 7): +0.034 at the start, decaying to +0.012.
  - The commanded targets hardly move during the carry (+0.002 / +0.010): the grip is weak from the moment of
    closing; it does not loosen in transit.
  - Drops by squeeze in the first carry block:

    | squeeze in the first carry block | < 0.03 | 0.03–0.05 | 0.05–0.08 | ≥ 0.08 |
    |---|---|---|---|---|
    | drops / tall carries | 3 / 3 | 2 / 10 | 0 / 21 | 2 / 17 |

    Both ≥ 0.08 drops decayed fast; one was a lying box.
  - In drops the target is slightly lower (0.910 vs 0.924) and the fingers closed further (0.871 vs 0.852): less
    box between the fingers, consistent with the misaligned grasps of F9.
  - The scripted controller (6 scenes) squeezes the same on average (+0.062) but has no low tail (p10 +0.043). It
    servoes an absolute finger target (`closed` + 0.1–0.2 rad); the student integrates deltas without seeing the
    targets or the squeeze.
  - Small sample (7 drops). Correlational: no intervention on the squeeze yet.
- **Scripted per-box time** (6 scenes, steps per phase, median), 357 in total:
  - free space: clear 7, approach 35, transport 84, retreat 16 (142);
  - contact / precision: descend 47, lift 34, lower 48 (129);
  - fixed waits: close 25, release 30, settle 31 (86).
  - The scripted controller itself places the 4th box at ≈ step 1500.
- **Speed headroom** (scripted with recovery, privileged, no rendering, the first 30 tuning scenes). Saturated
  wrist steps in clear / approach / transport / retreat are multiplied by K (env cap 0.015 m/step):

  | K | full stack | 4th placement, median | failures |
  |---|---|---|---|
  | 1 | 30 / 30 | 1511 | none |
  | 1.5 | 30 / 30 | 1324 | none |
  | 2 | 30 / 30 | 1259 (−252) | none |
  | 3 | 19 / 30 | 1250 | 17 phase timeouts, 6 lost objects, 5 unstable placements |

  - K = 2 nearly doubles the slack (≈ 285 → ≈ 536 steps), enough for one recovery.
  - The waits (settle 31 steps per box is pure waiting) are untested.
  - The student copies its expert's speed (F9: same phase times), so a faster student needs faster
    demonstrations.

**F12. G0 in closed loop: next-box confusion and a rule deadlock (its offline fit: F13)** (2026-12-07 ≈ 21:30 EST; `checkpoints/subgoal/g0`, block logs of E0t and R2d; one-off scripts, not kept).
- **Training (T0).** The val loss reaches its minimum 3.07 at step 3000 and stays flat; train loss falls 3.4 → 0.17
  (val / train 1.58 at the best checkpoint, 18 at the end). The offline reading first written here ("92% of val
  frames within 0.25, so the mapping generalizes") was wrong: the median and the 0.25 share hide the tail that
  carries the val loss. See F13 (the user's objection, 2026-12-07 ≈ 21:15 EST).
- **Closed loop (E0t).** The online error ("driving subgoal vs rule g1", the net's subgoal against the rule's
  label in the state the net itself produced) is median 0.42 per episode; 39% of blocks are within 0.25 (the
  same threshold gives 92% offline, F13).
  - It is already at 56% in the first 60 blocks of each episode, 44% before the first failure and 30% after it.
  - By rule type: pre_lower 91%, pre_release 90%, pre_close 77%, pre_lift 75%, pre_retreat 59%,
    pre_transport 47%, pre_return 37%, pre_descend 20%.
- **The dominant failure is the next box.**
  - 54% of all E0t blocks sit in stretches of ≥ 20 blocks with the same rule label "pre_descend (approach)"
    (R2d: 6%).
  - 22% of E0t's lifts (63 of 283) take a box the rule did not target (R2d: 1 of 473).
  - Example, scene 220000, steps 1245–1420:
    - the rule targets box 0 (short, x = −0.17);
    - the hand moves past it toward box 2 (tall, x = −0.34);
    - the net's subgoal follows the hand (d1 0.13 → 1.5), and the hand lifts box 2.
  - Likely cause: with 3 latents of context the net can read the hand's motion, and on oracle data "the box the
    hand is heading to" is always the target (a copycat shortcut). Off the oracle's states the shortcut feeds on
    itself. Testable with the context-1 ablation.
  - The order (height, then −mass) is visible but subtle: mass = colour density (blue 600, orange 950, purple
    1300 kg/m³) × size, and edges differ by 5 mm.
- **The post-placement stall in the user's video is a rule deadlock, not a missed switch.**
  - Scene 220000, steps 750–1230 (video 1:16–2:03): the tall box 3 was released crooked. It never counts as on
    the tower (`tower [1]`), and at step 1240 it falls off and is flagged tipped.
  - Throughout, the rule says "placing" → pre_retreat on box 3: hand open, box upright on the tower. That target
    is unreachable while the box leans; the planner's best score stays 0.1–0.26, against ≤ 0.03 normally.
  - The net reproduces the rule label closely (d1 0.01–0.07).
  - Long "placing" stretches: E0t 32 (1,311 blocks), R2d 3 (158 blocks). The oracle rarely produces the crooked
    placements that trigger it. Rule stall events: E0t 162, R2d 11.
- **In `--kind subgoal` videos the SUBGOAL image is the rule's g1 ("rule label (not driving)").** The net's own
  subgoal is a latent and is not shown. When the hand ignores the image, the net usually asks for something else
  (d1 > 0.25 in 61% of blocks; the panel prints d1).
- **How to judge a generator** (ordered by cost; item 1 corrected 2026-12-10, F14):
  1. Offline decision accuracy on val scenes at switch frames (F14), against train (memorization) and the 1-NN
     baseline. The err1 median and the d1 < 0.25 share are not used: they follow the easy frames.
  2. Online agreement with the rule in the net's own states (`--rule-labels`), by rule type and before / after
     the first failure. (Withdrawn 2026-12-10: "the gap to 1 is the cost of the distribution shift". G0 is
     already wrong offline at the decisions, F14.)
  3. Mechanism counts from the block logs: lifts of a non-target box; stretches of ≥ 20 blocks with one rule
     label.
  4. Task metric, paired with the rule oracle on the same episodes.

**F13. Why G0's val loss plateaus: little generalization beyond lookup, and a label-noise floor of ≈ 0.04**
(2026-12-07 ≈ 21:25 EST; inference only on `dataset/subgoal/c0` with `g0/best.pt` (step 3000) and `final.pt`
(step 20000); one-off scripts, not kept; errors in gap2 units, val loss = mean × 39.6; gap2 ≈ the latent's total
variance, 39.7).
- **The val curve looks flat because the first eval comes at step 1000.** The untrained net (= "predict the
  current latent") has val error 0.687 mean. Step 1000 reaches 0.091 and step 3000 0.077 (−89% in total), then
  nothing.
- **Training memorizes the tail:**

  | | train mean / median / p99 | val mean / median / p99 | share of val loss in the worst 10% of frames |
  |---|---|---|---|
  | best (step 3000) | 0.050 / 0.008 / 0.76 | 0.077 / 0.008 / 1.13 | 74% |
  | final (step 20000) | 0.004 / 0.003 / 0.02 | 0.077 / 0.004 / 1.39 | 86% |

  The medians match. The whole train/val gap is in the tail, which `final` fits on train and not at all on val.
- **The MLP adds little beyond lookup.** On 10,000 val frames, with the same 3-latent input:
  - 1-NN label 0.145;
  - 5-NN label average 0.096;
  - 20-NN label average 0.088;
  - G0 0.077.

  Val frames sit close to training frames: median 0.011 gap2 to the nearest training context (p90 0.056), less than
  one block of motion (median 0.013).
- **Predictions jitter where the label does not change.** On 88,540 consecutive val pairs with the same rule label:
  - label change: mean 0.0018;
  - G0 output change: best 0.031 (p99 0.62), final 0.039 (p99 0.93), 17× the label.

  Under random input noise the net is smooth: 0.01 gap2 of input noise moves the output by 0.008 (best) / 0.017
  (final). So it reacts strongly in the directions the data vary along, not in random ones.
- **Near-identical inputs carry different labels.** For each of 20,000 training frames, take the nearest
  training context from another episode. 79% of them lie < 0.03 gap2 away, within the val → train range.
  - Their labels differ by 0.080 on average. For two noisy draws the noise variance is half of that: a floor of
    ≈ 0.04 that no network can go below with these inputs.
  - By input distance: 0.003–0.01 gives label difference 0.036; 0.01–0.03 gives 0.125.
  - 67% of the label difference comes from pairs whose rule **type** differs (4.6% of pairs):
    pre_lift ↔ pre_transport 330, pre_release ↔ pre_retreat 93, pre_close ↔ pre_descend 83, pre_close ↔ pre_lift
    66, pre_lower ↔ pre_release 63.
  - These are the phase switches the rules decide from privileged thresholds (box off the table, support
    contact, finger flexion, mm distances) with debouncing and hysteresis, which the images barely show.
  - The same-type large differences are almost all pre_descend (528 of 537): a different next box or target.
- **Reading.** G0's val error (0.077) is about twice the floor (0.04). The user is right on two counts: the net
  barely generalizes (≈ lookup; it memorizes and jitters), and early stopping was its only regularizer (dropout
  was removed on 2026-12-07). At best, regularization or more data closes the gap to the floor, 0.077 → ≈ 0.04.
  The rest is the label definition: switch moments and the next-box choice that the latents do not determine. A
  plain L2 regressor averages those on unseen frames and memorizes them on seen ones.
  - **2026-12-10 (F15).** For the next box this reading holds: colour and edge are only weakly encoded in z, so
    the mass-ordered choice is close to noise from the latent's point of view. (A correction posted earlier that
    day claimed the opposite; it was withdrawn.)
- **Better offline metrics:** superseded by F14 (decision accuracy at switch frames).

**F14. G0 does not learn the decisions; the frame-averaged metrics hid it** (2026-12-10 ≈ 15:30 EST, Claude,
after the user's objection that the evaluation is misleading. Inference only, on CPU (the NVIDIA driver was not
loaded), on `dataset/subgoal/c0` val: 302 scenes, 99,006 frames. Checkpoints `g0/best.pt`, `g0/final.pt` and
`g0-c1/best.pt`. One-off scripts, not kept.)
- **Metric: decision accuracy.** Each prediction "picks" the nearest rule label g1 in its own episode. It is
  correct if that label has the frame's own (type1, box1). "Switch" = the first block after a (type1, box1)
  change: the decision moment, before the trajectory shows the answer. 10% of frames are switch frames.

  | predictor | val, all frames | val, switch | train, all frames | train, switch |
  |---|---|---|---|---|
  | hold (ĝ = current latent) | 37.4% | 3.8% | | |
  | 1-NN train label (20k val frames) | 85.2% | 75.1% | | |
  | G0 best (step 3000) | 92.1% | 81.5% | 95.1% | 84.0% |
  | G0 final (step 20000) | 92.2% | 82.9% | 99.9% | 99.7% |
  | G0-c1 best (step 4000) | 90.5% | 80.3% | 94.6% | 85.0% |

  - From step 3000 to 20000, val decision accuracy stays flat while train goes to 99.9%. The net memorizes the
    decisions; it does not learn them. Over the same span, the val err1 median fell 0.0083 → 0.0038, on the easy
    frames only.
  - Wrong frames are 7.9% of val frames but carry 63% (best) / 77% (final) of the val loss. 52% of them lie
    between two labels (L2 averaging); 21% are clean picks of another label.
  - Main confusions (val, best): pre_descend → another box's pre_descend 2,282 frames; pre_lift ↔ pre_transport
    1,455; pre_close ↔ pre_descend 713.
- **Next box** (pre_descend before any failure, the first 3 blocks of the segment, G0 best):

  | situation | frames | accuracy |
  |---|---|---|
  | the same-height rival is already placed (choice forced by height) | 1,918 | 91.0% |
  | two same-height boxes left, chosen by mass: different colour, same edge | 218 | 73.4% |
  | same, different colour, different edge | 783 | 68.3% |
  | same, same colour, different edge (5–10 mm) | 149 | 65.1% |
  | same, same colour, same edge (tie → slot index) | 33 | 90.9% |

  - Accuracy does not rise with the mass gap: rival / chosen mass < 0.75 gives 72.9%, 0.75–0.9 gives 57.3%,
    and ≥ 0.9 gives 70.8%.
  - (Withdrawn the same day, F15: "same size + different colour is plainly visible, so 73% is a learning
    failure". It is visible in the pixels, but the latent encodes colour only weakly.)
  - Per decision: of 1,401 pre_descend segment starts in val, the first 3 blocks are mostly right in 82.0%.
    There are ≈ 4.6 such decisions per episode.
- **Reading, against the user's three hypotheses (2026-12-10).**
  - Capacity: not the limit. `final.pt` fits train to 99.9% decision accuracy (loss 0.004 gap2).
  - Input history: context 3 (z_t, z_t−1, z_t−2) is already the default. Going 1 → 3 adds 1.6 pp, mostly on
    lift / transport timing. The next-box decision needs no history: all boxes are in the current frame.
  - Data: the limit is the number of decisions, not the frame count (888k). About 90% of frames say "keep going
    to the target the hand already heads for", which the oracle trajectory itself shows. The decisions are
    ≈ 4.6 next-box choices per episode, and only ≈ 5.4k mass-ordered choices in 2,698 train scenes. The L2 loss
    weights them by their ~10% share of frames.
  - The offline model is not good; the closed loop exposes these errors, it does not cause them. This supersedes
    F12's offline reading ("92% within reach"). For the next box, F13's noise reading stands (F15).
- **Training log (proposal, not implemented).** One line per eval: train / val loss in gap2 units; decision
  accuracy on all frames and at switches, train and val; next-box accuracy. Print the hold and 1-NN baselines once
  at the start. The per-type, per-switch-distance and novelty tables go to TensorBoard and metrics.json only.

**F15. The frozen latent barely encodes box colour and size, so the mass-ordered next box is near-unobservable
from z** (2026-12-10 ≈ 15:45 EST, Claude, after the user asked whether the latent encodes colour at all. GPU
again after the driver fix. `dataset/subgoal/c0`: 2,698 train / 302 val episodes. One-off probe script, not kept.)
- **Encoder.** smwm-c3: a ViT (patch 8) on the 128×256 RGB frame, CLS token → 192-d. It was trained with a
  next-embedding prediction loss, so nothing forces it to keep appearance it does not need for dynamics.
- **Probes** on z-scored latents: softmax regression (linear), or an MLP with 2 × 512 hidden units, with
  cross-entropy. For A and B the inputs are the first 10 frames of each train episode (all boxes on the table,
  hand at home) and z_0 of each val episode. Box i always starts in slot i.

  | probe target (val) | chance (majority) | linear | MLP |
  |---|---|---|---|
  | A. per slot: tall vs short (85 vs 55 mm) | 53% | 81.2% | 95.5% |
  | A. per slot: material = colour (3 classes) | 37% | 59.3% | 83.4% (train 77.8%) |
  | A. per slot: edge 50 / 55 / 60 mm | 36% | 42.5% | 55.4% |
  | B. mass order inside the short pair | 51% | 59.6% (train 80.1%) | 65.2% (train 89.5%) |
  | B. mass order inside the tall pair | 52% | 63.6% | 67.5% |
  | C. next box at pre_descend decisions (first 3 blocks), 4-way, from z_t | | 52.2% | 74.9% |

  C by group (MLP): forced by height 82.7% (1,918), mass choice with different colours 63.8% (1,001), mass
  choice with the same colour 53.8% (182). G0 on the same groups: 91.0%, ≈ 69%, ≈ 65%. G0 sees 3 latents, so
  the hand's first motion toward the box helps it.
- **Reading.**
  - The decision the rule makes from mass (density by colour × edge²) is close to a coin flip given z. More
    data, more history or a larger net cannot recover information that the input does not carry. It only
    memorizes (train 99.9%). This is the main cause of G0's next-box errors.
  - A cross-entropy classifier on the same z (C) does no better than G0. A classification head stops the
    averaging between two boxes, but it cannot add the missing information.
  - Remedies, in order of cost:
    1. Make the rule's choice depend only on what z carries: height first (95% decodable), then a visible
       tie-break (for example the slot closest to the tower, or a fixed slot order) instead of mass. Check with
       the rule oracle on the tuning set that the task metric does not drop.
    2. Where several subgoals are equally valid, let the generator commit to one: a categorical head over
       (type, box) plus the latent of the chosen class, not a single L2 mean.
    3. Keep mass order only with an input that carries colour and size: an image encoder trained for the
       generator. The 5 mm edge steps are 1–2 px at 128 px.
  - The phase switches (pre_lift ↔ pre_transport, pre_close ↔ pre_descend) use privileged contact and finger
    thresholds. They are the second error source: probably a 1–2-block timing ambiguity. Not probed yet.

**F16. What the policy lacks without a subgoal: the teacher's decisions that z does not show** (2026-12-10 ≈ 16:00
EST, Claude's reading of the code and F1 / F10 / F15, after the user's question. No new runs.)
- **Teacher vs student inputs.** The privileged MLP teacher, which generated the course BC data, sees per box:
  size, mass and friction (`task.static_features`), contact counts, the hand's normal force, velocities, plus
  the time fraction (`task.features`). p-goal sees only z_t (context 1) and replans every block (execute 1).
- **So the BC data has the generator's problem too.** Wherever the teacher's action depends on something z does
  not carry, the same z comes with different actions:
  - the next box: mass order, near chance from z (F15);
  - grip and lift timing: contact force and squeeze (F10).
- **The every-80 subgoals fill that gap.** They are frames of a privileged scripted rollout of the same scene,
  so they carry those decisions into the policy. Hence F1's +1.1 boxes: grasp failures per attempt halve, and
  the placement steps match the scripted run.
- **Consequence for a z-only generator.** It cannot supply information that z lacks. It can still give the
  policy:
  1. a consistent choice where the teacher's choice looks random from z (a deterministic function of z);
  2. commitment: the decision held fixed across per-block replans;
  3. decisions in states the BC data rarely covers (re-grasp after a drop, rebuild after a collapse).

  It cannot give invisible physical quantities (squeeze, mass).
- **Consequence for the rules.** Each decision should be a function of what z carries plus the rule's own memory:
  - box order by height (95% decodable), then a spatial tie-break instead of mass;
  - phase switches on visible geometry, or left to the policy, instead of contact or finger-settle thresholds.
  - Order of checks:
    1. offline learnability of the new labels: compute them from the stored `qpos`, then probe them from z as
       in F15;
    2. the rule oracle on the tuning set, to see that placement does not drop;
    3. only then collect data and train.
- **Not verified:** whether the policy without a goal dithers between boxes (the commitment part). The block
  logs of a null-goal run would show it.

**F17. The user's simplified keyframe design, checked against what z carries** (2026-12-10 ≈ 16:40 EST, Claude.
GPU probes on `dataset/subgoal/c0` (train-scene frames → val-scene frames). The targets come from the stored
`qpos`: wrist 0:3, fingers 3:25, box b at 25 + 7b. One-off scripts, not kept.)
- **Proposal (the user).** The subgoal decides only two things:
  - hand empty: grasp the table box nearest the hand (keyframe: hand on the box, fingers just closed);
  - box in hand: place it on the tower (keyframe: box resting on the tower, fingers just opened).

  Predicted every block, so drops and misplacements are handled from the live state. No height / mass order.
  G0 never predicted mid_transport / mid_return: they are in `labels.TYPES` but not in `rules.KEPT`, and c0 has
  none. pre_return raises the hand at its current xy and does not depend on the next box.
- **What z carries** (MLP probe, 2 × 512):

  | quantity | val error / accuracy |
  |---|---|
  | wrist xyz | median 0.1–0.2 cm, p90 ≤ 0.5 cm |
  | lift of the active box above its rest height | median 0.2 cm; "lifted > 3 cm" 98.5% around lift-off |
  | finger closure (mean flex qpos) | R² 0.985, median error 0.008 rad of a 0.42 rad range |
  | tower top height | median 0.4 cm, p90 1.4 cm |
  | number of boxes on the table | 98.3% |
  | slot k still holds its box (per slot) | 91–95% |
  | position of the table box nearest the hand | hand < 5 cm away: 0.9 cm; 10–20 cm: 5.5 cm; > 30 cm: 8.3 cm (p90 18 cm) |
  | mode under the current rule (grasp vs place types), within 2 blocks of a change | 76.4% (97% overall) |

  - The hand, the lift, the fingers and the tower height are clearly visible. The finger state is visible too, so
    the current rule's switch noise comes from its thresholds (finger settle velocity, contact counts, debounce),
    not from z.
  - Weak spot: where the *far* table boxes are. At a decision moment the hand is above the tower, 30+ cm from the
    boxes.
- **"Nearest box" has a tie at many decisions.** The two front slots sit at y = ±0.15 and the tower at y = 0. At
  9,245 pre_descend decision moments with ≥ 2 table boxes, the two nearest differ by < 3 cm in 15% and by < 5 cm
  in 28% (none in 5–10 cm). z cannot resolve a 1–5 cm difference at that range (8 cm error). Use a large-margin
  tie-break: nearest, but when the two nearest are within ~5 cm, a fixed side (or a fixed slot priority). The
  rule then depends on slot occupancy, the hand position and its own memory.
- **Switching: no fixed points.** A keyframe that, once reached, does not flip the mode condition stalls the
  policy: the target equals the current state. That is how F12's post-placement stall arose: the rule waited for
  "box counted on the tower". Proposed keyframes, each reached state flipping a visible condition:
  - grasp: hand closed on the box, box lifted ~3 cm (lift-off also proves the grasp: a failed grasp leaves the
    box on the table and the mode stays "grasp");
  - place: box on the tower, hand open and raised a few cm (the raise keeps the next approach from dragging or
    sweeping the tower, which is what pre_retreat / pre_return do now).

  Mode = "is a box lifted in the hand", recomputed every block, with label margins (enter "place" at > 3 cm,
  leave below ~1 cm) and optionally a 2-block debounce at deployment.
- **Distance.** Without waypoints, a grasp phase lasts 37 blocks (median; p90 53) and a place phase 41 (p90 47);
  95–97% exceed 24. p-goal was trained with hindsight goals 1–24 blocks ahead (`--goal-offset 1 24`), and the
  planner scores a 16-block rollout. Add one waypoint per phase that needs no extra decision: "hand above the
  chosen box at clearance" and "box above the tower at clearance". That gives four subgoals per box, ~15–22
  blocks each. A waypoint belongs to its own phase and is issued only after the previous phase ends, so it never
  depends on a later choice.
- **Order of checks:**
  1. Rule oracle on the tuning set: 2-subgoal vs 4-subgoal design, nearest + tie-break vs short-first, against
     R2d (3.62 / 3.35) and R2-ref (3.00).
  2. Offline learnability of the new labels: mode, chosen box, waypoint vs keyframe, computed from `qpos` and
     probed from z.
  3. Collection and training.

**F18. The planner's L2 barely sees the box; next-box rules from z top out near 90% at the decision**
(2026-12-10 ≈ 17:10 EST, Claude, after the user's two questions on F17. GPU. One-off scripts, not kept.)
- **Shortcut test.** Real c0 val frames re-rendered from the stored qpos (re-render vs stored latent:
  0.0000 gap2), edited, encoded. Distances in gap2 units, the planner's unit (`ExternalSubgoalAgent._score`:
  raw L2 / gap2, minimum over the 16 predicted steps). Medians over 61 place and 64 grasp keyframes:

  | keyframe vs | gap2 |
  |---|---|
  | place (box on the tower, hand open, raised 4 cm) vs box fallen beside the tower | 0.057 |
  | ... vs box back in its slot | 0.060 |
  | ... vs box on the tower shifted 1 / 2 / 3 cm | 0.0006 / 0.0022 / 0.0070 |
  | ... vs box tilted 15° + 1.5 cm | 0.0024 |
  | ... vs hand not raised (released, still at the box) | 0.10 |
  | ... vs hand closed instead of open | 0.84 |
  | ... vs real frame 1 / 2 / 4 blocks before the release | 0.22 / 0.45 / 1.00 |
  | grasp (box lifted ~3.5 cm, hand closed) vs closed hand lifted, box left on the table | 0.0034 |
  | ... vs box lifted 1 cm | 0.0017 |
  | ... vs open hand (box lifted or not) | 0.70 |
  | ... vs real frame 1 / 2 / 4 blocks before | 0.076 / 0.13 / 0.13 |

  - The score is the hand: fingers 0.7–0.84, a 4 cm wrist height 0.10. The box adds 0.002–0.06.
  - A grasp keyframe is matched equally by a closed hand lifted without the box. A place keyframe is matched
    better by "released early, box fell, hand raised" (0.057) than by "box placed, hand not yet raised"
    (0.10). The user's two concerns hold.
  - The MLP probes (F17) read the box lift to 2 mm from z, so the information is in z. The L2 score weights
    it at almost nothing.
- **Consequences.**
  - The box's success has to be judged by the decision (rule / generator, reading z nonlinearly), not by the
    planner's score.
  - Every switch should change the hand pose or the fingers, the part the score sees. The finger order should
    be explicit: open at the grasp pose, then closed at the grasp pose, then lifted; on the tower closed, then
    open and raised. Without a "closed, box resting on the tower" subgoal, releasing early costs the score
    nothing.
  - That is close to kf8's 8 types. The gain over kf8 is in the box choice and in visible, margin-based switch
    conditions, not in fewer keyframes. pp4 / pp2 test this empirically (commands in §5).
- **Next-box rules from z** (MLP on z_t, hand-empty train frames → val; 5 classes: the chosen box's starting
  slot, or "off its slot"):

  | rule | val decision moments (first 3 blocks of pre_descend) | all hand-empty frames |
  |---|---|---|
  | A nearest | 86.7% | 92.3% |
  | B boxes off their slot first, then fixed slot order | 90.1% | 90.2% |
  | C nearest, ties (< 5 cm) to smaller y | 89.6% | 92.8% |
  | D short first, then nearest | 81.7% | 89.6% |

  - C by hand-to-target distance: < 5 cm 98.6%, 5–15 cm 90.2%, > 35 cm 85.9% (A is the same within 1 pp).
  - At decision moments (hand above the tower) the two nearest boxes tie within 5 cm in 23%.
  - No rule built from the boxes' positions gets past ~90% at the decision moment. From 30+ cm away, z only
    roughly knows which slots still hold a box (91–95% per slot, F17). That limit belongs to the latent, not
    to the rule.
  - C is chosen. Its errors are cheap: the label is "nearest to the hand", so a box the hand already heads for
    becomes the label as it approaches (98.6% within 5 cm), and an empty slot shows itself up close. B stays at
    90% up close and argues with the hand's own heading. D costs 8 pp.
- **Implemented** (`subgoal/rules.py`, `Bands.order`, `order_tie`, `design`, `lift_kf`, `raise_kf`; defaults =
  rules v2 / R2d). Unit tests: `tests.test_rules` 21 (6 new) and `tests.test_subgoal_net`, all pass.
  - Smoke test by Claude: `--kind rule` on 2 tuning scenes for `nearest`, `pp4`, `pp2`. All run;
    `rule_bands` is recorded in `report.json`. Too small for any reading.

**F19. The oracle needs the policy's own visible order (short boxes first); mass does not matter; the coarse
keyframes add the predicted shortcuts** (2026-12-10 ≈ 18:30 EST; O1–O4 in §3, the user's runs; analysis by Claude
from `report.json` and the block logs; one-off scripts, not kept.)
- **Order is the dominant factor.**
  - O2 (short first, then nearest) ties R2d: +0.04 max, +0.06 final. Dropping mass costs nothing.
  - O1 (nearest) loses 1.22: the first placed box is tall in 44% of episodes (R2d and O2: 0%).
  - On the 11 scenes where O1 happens to place the same first two boxes as R2d, it matches it (3.73 vs 3.55).
    On the other 89 it falls to 2.24. The 'nearest' code is not broken; the order is the cause.
- **How O1 fails: the policy stalls.**
  - Stretches of ≥ 40 blocks with one rule target:

    | run | stretches | blocks | main ones (blocks) |
    |---|---|---|---|
    | R2d | 11 | 653 | |
    | O1 | 103 | 7,627 | pre_retreat "placing" 2,330, pre_descend 2,250, pre_lift "at grasp pose" 1,935, pre_lift "closing" 810 |
    | O2 | 9 | 542 | |

    The hand reaches the grasp pose but does not close, or sits on the tower but does not open.
  - Grasp failures per attempt (short / tall): R2d 0.04 / 0.07, O1 0.13 / 0.15, O2 0.05 / 0.07.
  - Even O1's failure-free episodes place only 2.91 (R2d 3.96). Median step of the 2nd placement: 957 vs 651.
  - Target-box switches while approaching: 0.13 per episode. The 'nearest' label does not dither.
  - Collapses barely change (0.21–0.26 vs 0.18 per episode). A tall base is not mainly a physics problem: max
    2.09 with a tall base, 2.63 with a short base, both far below R2d.
- **Reading (consistent with F15 / F16).**
  - p-goal learned the teacher's order as the student sees it: short boxes first, since height is visible;
    within a height pair the order looks random, since mass is not visible.
  - A goal that keeps that visible part (O2) stays in the policy's training distribution. One that grasps a
    tall box while a short one waits (O1), or sets a short box on a tall base, does not, and the policy
    hesitates.
  - So the rule may drop only what the policy cannot see. The order is not free.
- **Keyframe design (O3 / O4 vs O1, same order).**
  - Task metric: pp4 ties O1; pp2 is worse on final (−0.39 [−0.69, −0.09]). O1's 2.4 is a floor that hides much
    of the effect.
  - Mechanism counts, O1 → pp4 → pp2:
    - grasp failures per attempt (short): 0.13 → 0.27 → 0.45;
    - drops per lift (short): 0.11 → 0.39 → 0.50;
    - rule stall stretches: 103 → 121 → 274.
  - pp2's stalls sit at the grasp keyframe: 178 stretches, 14,196 blocks, about 40% of all its blocks. That is
    F18's shortcut: a closed hand raised without the box scores like the grasp keyframe.
  - pp4's extra short-box drops fit a grasp closed while lifting (no closed-at-the-box step) and early
    releases.
  - Confound: O3 / O4 changed the order together with the design (Claude's run design, assuming any order works
    for the oracle). The clean test is pp4 / pp2 with `short_nearest`, against O2 (O5 / O6, §5).
- **For the generator line.** Under the policy's order the label is "short first, then nearest". In F18 that rule
  (D) was 81.7% decodable from z at the decision moments (nearest alone 89.6%), and its errors do not correct
  themselves as the hand approaches the way the nearest rule's do. That is the next learnability question.

**F20. Where kf8 gets stuck: rule fixed points (rare in the oracle) and the network's wrong targets (most of G0's
time); short-first box choice from z** (2026-12-10 ≈ 19:30 EST, Claude, after the user asked how kf8's switching
and stalls get solved. Block logs of E0t (G0 closed loop) and O2 (oracle), plus GPU probes on c0. One-off scripts,
not kept.)
- **Stretches of ≥ 20 blocks with one rule label.** Idle = the hand moves < 3 mm per block (median). "Net off" =
  the driving subgoal is ≥ 0.25 gap2 from the rule's g1.

  | run | blocks in such stretches | main parts (blocks) |
  |---|---|---|
  | G0 closed loop (E0t, 35,900 blocks) | 24,314 (68%) | approach with net off 17,547 (14,277 moving, 3,270 idle); pre_retreat "placing" idle 1,275 (865 net agrees, 410 off); pre_transport net off 1,505 |
  | oracle O2 (32,888 blocks) | 6,407 (19%) | mostly normal long phases (pre_lower 3,607 and approach 2,001, hand moving); idle: pre_lift "closing" 329, pre_retreat "placing" 136, pre_close "over_box" 105, pre_lift "at grasp pose" 56 |

  - G0's dominant failure is wandering: during an approach it asks for another target (d1 ~1.2) while the hand
    moves. That is the label (mass order) plus L2 averaging, not a deadlock.
  - The post-placement stall the user saw is a real fixed point: 3.6% of G0's blocks, 0.4% of the oracle's.
    Every idle stretch in the oracle is a rule fixed point: a keyframe is reached, or cannot be reached, and
    the switch condition never fires.
- **Why the rule has fixed points.** Three switches depend on quantities that reaching the keyframe does not
  imply, and that the image barely shows:
  - pre_lift → pre_transport needs `grip` (≥ 2 hand parts, thumb pressing: contacts) and finger settling (a
    velocity). Closed fingers without a registered grip sit at the "closed hand on the box" keyframe for good
    (108 blocks in scene 220023).
  - pre_close → pre_lift needs the wrist within 7 mm of the grasp pose (or a contact). A hand 1 cm off waits
    (105 blocks in scene 220055).
  - pre_retreat → pre_return needs the fingers within 0.06 rad of the open profile. A hand pressed against a
    leaning box cannot open that far (F12, scene 220000).

  These same thresholds are why the switch labels are hard for the generator: G0 is right on 81.5% of switch
  frames (F14), and the grasp-vs-place mode within 2 blocks of a change is decodable on 76% (F17).
- **Short-first box choice from z** (the rule now used; val decision moments, MLP; "valid" = the predicted slot
  holds a box of the right height class):

  | input | next box exact | valid | "slot k still holds a short box" |
  |---|---|---|---|
  | z_t | 80.8% | 82.5% | 96.3–97.5% |
  | z_t, z_t−1, z_t−2 | 84.6% | 85.4% | 96.7–97.8% |
  | z_0 + z_t (first frame as layout memory) | 88.6% | 89.1% | 96.5–98.4% |

  - Height itself is visible: tall vs short per slot is 95.5% from z_0 (F15) and 96–98% per slot here.
  - The choice combines four such facts plus "nearest", which is why it lands at 81–89%. The first frame helps
    by 8 pp; this is where history earns its place.
- **Proposed fix (rules v3, kf8 kept; not implemented):**
  1. Every switch fires when the current keyframe is reached, measured on visible geometry or finger closure,
     with enter / stay margins:
     - pre_close → pre_lift: wrist within ~1.5 cm of the grasp pose;
     - pre_lift → pre_transport: fingers closed to the grasp posture (finger closure is R² 0.985 visible, F17),
       no contact test;
     - pre_release → pre_retreat: the box bottom within ~1 cm of the tower top and its xy within ~2.5 cm, no
       support-contact test;
     - pre_retreat → pre_return: fingers clearly opened (past the midpoint between closed and open), not fully
       open.
     - The other switches are already geometric.
  2. Every keyframe gets a failure exit to a target that differs in hand pose or fingers (what the planner's
     score sees, F18):
     - pre_transport with the box not rising with the hand (box lift < 1 cm while the wrist is ≥ 2 cm up) →
       pre_close (open hand at the grasp pose), i.e. retry;
     - a box that falls after release → a table box again.
  3. Generator: discrete decisions (keyframe type + target slot) plus the latent for that decision, instead of
     one L2 mean. This commits instead of averaging, allows deployment hysteresis (a backward switch needs 2
     consecutive blocks, like the rule), and gives the decision metrics directly. Input: z_0 + the last 3
     latents.
  4. Agent watchdog (deployment only, not in the labels): if the hand idles for 20 blocks under one decision,
     back off to the previous keyframe.

  Check order: rules v3 in the oracle on the tuning set against O2 (idle stretches must fall and placement must
  not drop); then collect with v3; then train.

**F21. Rules v3 implemented: kf8 switches on what the image shows, no fixed points** (2026-12-10 ≈ 20:15 EST,
Claude, on the user's go-ahead; `rules.Bands.switching = 'v3'`, default `v2`, so R2d and O1–O6 are unchanged.)
- **Calibration** (c0, 80 val episodes; finger closure 0 = the box's open profile, 1 = its calibrated
  closed-on-box posture, least-squares over the flexion joints; p5 / median / p95):

  | situation | closure |
  |---|---|
  | open: pre_close, pre_return | −0.07 / 0.01 / 0.14 |
  | carrying: pre_transport, pre_lower, pre_release | 0.84–0.95 / 1.03–1.04 / 1.19–1.22 |
  | at v2's lift switch (pre_lift → pre_transport) | 0.84 / 0.98 / 1.16 |
  | at v2's release (pre_retreat → pre_return) | 0.06 / 0.26 / 0.38 |

- **v3 changes, all in `raw_decision`:**
  - wrist at the grasp pose within 1.2 cm (enter) / 2 cm (stay), instead of 7 / 15 mm;
  - lift (pre_transport) once closure ≥ 0.85 (stay 0.70), at the grasp pose or for a gripped resting box. No
    contact grip and no finger-settle test. Meant to remove the "closed on the box, no grip registered"
    fixed point (108 blocks in scene 220023). O7: grasp-phase idling remains (F22);
  - closed within 3 cm of the box but off the grasp pose, not holding it → pre_close ("reopen"): an open-hand
    target, so the planner's score sees the change (F18);
  - "closing" (pre_lift before the pose) is detected by closure > 0.3 instead of a hand contact;
  - a box in the hand whose bottom is within 6 mm (stay 15 mm) of the tower top and within 2.5 cm in xy →
    release (pre_retreat "set_down"). No wait for the support contact, so a crooked box is still let go;
  - released = closure ≤ 0.5 (in placing, done and at-tower cases). Removes the "hand pressed on a leaning
    box cannot open fully" fixed point (F12); confirmed in O7 (placing idle 136 → 0 blocks, F22).
  - The failed-lift exit was already there: a hand that rises without the box falls back to pre_close by
    position.
- **Checks by Claude:**
  - `tests.test_rules` 27 tests (6 new for v3; each asserts v2's old outcome as well), plus
    `tests.test_subgoal_net` and `tests.test_goal_policy`: all pass.
  - Smoke test: `--rule-bands '{"order": "short_nearest", "switching": "v3"}'` on 4 tuning scenes runs; the new
    branches fire ("closed" 55 blocks, "set_down" 11, closure-based "closing" 25). Too small for any reading.
- **Not done yet:** the generator side of F20 (discrete decision + latent, hysteresis at deployment) and the
  deployment watchdog.

**F22. O7 (rules v3) keeps O2's level; v3 removes the placing stall but not the grasp-phase idling; 3,000 scenes
sit on the data plateau** (2026-12-10 ≈ 21:10 EST; O7 is the user's run, the analysis Claude's.)
- **O7 vs O2** (paired, 100 tuning episodes): max +0.00 [−0.14, +0.14], final −0.15 [−0.43, +0.13], success
  59% vs 58%.
  - Faster: median step of the 1st–4th placement 272 / 622 / 1005 / 1457 vs 283 / 646 / 1044 / 1509.
  - Grasp failures per attempt (short / tall): 0.07 / 0.06 vs 0.05 / 0.07. Drops per lift: 0.08 / 0.21 vs
    0.09 / 0.23. Collapses per episode: 0.30 vs 0.21. The rise in collapses may be the earlier set-down
    release; not resolved at n = 100.
- **Idle stretches** (≥ 20 blocks with one rule label, hand < 3 mm per block):
  - O2: 650 blocks (pre_lift "closing" 329, pre_retreat "placing" 136, pre_close 105, pre_lift at grasp pose
    56, pre_transport 24).
  - O7: 594 blocks (pre_lift "closing" 259, pre_close 155, pre_lift at grasp pose 93, pre_transport "closed"
    87).
  - The placing stall is gone. The grasp-phase idling remains, about 1.8% of blocks.
  - Suspect: some grasps stop below the 0.85 closure threshold. c0's carried boxes sit at 0.84–0.95 at p5, so
    the hand at a fully closed grasp still reads "closing". Not verified: the block logs carry no finger qpos;
    `--log-fingers` would show it.
- **Learning curves on c0** (MLP probes; scenes subsampled; val decision moments for the box, val frames
  within 2 blocks of a phase switch for the type, c0's v2 types as a proxy):

  | train scenes | next box (short first, then nearest; z_0 + z_t), exact / valid | phase type near switches (z_t..t−2) |
  |---|---|---|
  | 337 (12.5%) | 76.7% / 77.4% | 90.2% |
  | 674 (25%) | 85.8% / 86.5% | 91.0% |
  | 1,349 (50%) | 87.8% / 87.9% | 91.5% |
  | 2,698 (100%) | 88.6% / 89.1% | 91.7% |

  - Doubling 1,349 → 2,698 scenes adds 0.8 pp (box) and 0.2 pp (phase). With these inputs the ceiling is what
    z carries (F17 / F18), not the amount of data.
  - 3,000 rule-driven scenes are enough for round 0. More data is better spent on DAgger rounds (states the
    generator itself produces) than on more oracle-driven scenes.
- **Disk:** 397 GB free. c0 takes 3.4 GB (1.7 GB raw parts + 1.7 GB packed); c2 will be about the same.

**F23. Switching on "latent reached" (the user's question); v3 has its own fixed point** (2026-12-10 ≈ 21:40
EST; c0 inference by Claude, no runs.)
- **Privileged source vs visible content.** The rules read the simulator, but a label is learnable when the
  quantity it thresholds is visible in z.
  - v3's four new tests threshold visible quantities: wrist (z error 1–2 mm vs a 1.2 cm band), finger closure
    (R² 0.985), box lift (2 mm) and tower top (4 mm). The 6 mm set-down band is close to the combined error,
    so a ±1-block ambiguity there.
  - The case structure still runs on contact-defined predicates: `held` (lifted with hand contact), `grip`
    (≥ 2 hand parts with the thumb), `on_support` / `placed` (support contacts), `touch`, and `lost` (ground
    contact). Mostly they coincide with visible geometry; at their edges they are as invisible as v2's tests.
- **v3 fixed point (code).** Once a box is gripped, the pre_lift target is the live hand: `_hand_closed` returns
  the live fingers and the live box offset, so g1 equals the current state and the planner sees it as reached.
  - v2 moved on when the fingers stopped moving ("settled"). v3 waits for closure ≥ 0.85.
  - A grip that registers below 0.85 therefore never advances. c0: 5% of v2's lift switches happen at closure
    ≤ 0.84.
  - O7's remaining grasp idling (pre_lift "closing" 259 blocks, at grasp pose 93) fits this, plus targets the
    fingers cannot reach (a box blocks them below the calibrated posture). Not verified with finger logs.
- **Latent distance to the current rule g1** (c0, failure-free blocks; squared L2 / gap2, the planner's unit):

  | g1 type | last block before the rule switches: p10 / median / p90 | 3+ blocks earlier: p10 / median |
  |---|---|---|
  | pre_descend | 0.013 / 0.028 / 2.44 | 0.44 / 1.67 |
  | pre_close | 0.005 / 0.017 / 0.041 | 0.27 / 0.61 |
  | pre_lift | 0.000 / 0.000 / 0.000 (live target) | 0.003 / 0.28 |
  | pre_transport | 0.006 / 0.016 / 0.028 | 0.27 / 0.73 |
  | pre_lower | 0.006 / 0.013 / 0.021 | 0.16 / 0.62 |
  | pre_release | 0.007 / 0.026 / 0.074 | 0.21 / 0.41 |
  | pre_retreat | 0.076 / 0.174 / 0.312 | 0.68 / 1.03 |
  | pre_return | 0.171 / 0.314 / 0.469 | 0.71 / 0.99 |

- **Reading.**
  - As a "when" signal, latent reached works. For 6 of 8 types the rule switches at 0.013–0.028, far below the
    0.16+ of three blocks earlier, so ε ≈ 0.03 matches the rule. pre_retreat / pre_return switch earlier
    (0.17 / 0.31): the state test fires first there.
  - It cannot be the "whether it worked" signal (F18): a missed grasp is 0.0034 from the grasp keyframe, and a
    box fallen beside the tower 0.057 from the place keyframe.
  - It cannot handle an unreachable target either: the distance never gets small, the every-80 stall of §1
    item 3.
  - It is exactly computable at deployment from z and the generator's own subgoal, so the student need not
    learn it.
- **Proposal (rules v3.1, not implemented):**
  - A forward switch fires on the visible state test, or on latent reached (d < 0.03), or on latent converged
    (d has stopped falling for 3 blocks and d < 0.15).
  - Outcome checks stay state-based and visible and can send it back: the box not rising, so reopen; the box
    fell, so grasp it again.
  - A latch keeps a latent advance from being undone by the one-stage-behind state test. Only deeper
    regressions count as failures.
  - Converged far (d ≥ 0.15) for N blocks → back off one keyframe: the watchdog.
  - The oracle computes d from the same encoder latents, so the labels match deployment. Plumbing: z lives in
    the main process and the rule in the env worker, so d travels with the "act" message (one block late,
    the same at deployment).
  - Check: O8 (v3.1) vs O2 / O7 on the tuning set, with idle stretches and grasp failures, before C2a.

**F24. Rules v3.1 implemented: latent progress on top of v3** (2026-12-10 ≈ 22:30 EST, Claude, on the user's
go-ahead; `Bands.switching = 'v3.1'`, default still `v2`.)
- **Mechanism.** d = ‖z − g1‖² / gap2 of the target emitted in the previous block, from the encoder latents in
  the main process; it reaches the env worker with the "act" message, one block late.
  - Reached: d < 0.03.
  - Converged: no improvement of the best d by 0.005 for 3 blocks, with d < 0.15.
  - Either one advances to the next keyframe. The advance is latched while the state test is one stage
    behind; the state test ahead, two or more stages behind, or another box releases the latch.
  - Watchdog: 15 blocks without progress with d ≥ 0.15 in a grasp phase → back off one keyframe (pre_close →
    pre_descend, pre_lift / pre_transport → pre_close). The back-off is held until its own target is reached.
  - Exceptions:
    - a gripped pre_lift (live-hand target, d ≡ 0) lifts once the fingers stop closing ("settled"), which
      fixes F23's v3 fixed point;
    - pre_release releases only on "converged", not "reached" (2 cm of wrist error is d ≈ 0.03).
- **Data.** `--save-latents` now also stores the state-only decision (`type1_raw`, `box1_raw`, before the latent
  layer and the hysteresis).
  - The latent layer depends on history (latch, progress counters), so a frame-wise network cannot learn it.
  - The deployment agent should run it itself, from z and its own subgoal, on top of a classifier trained on
    the state-only decision (model B).
  - `pack` records `rule_bands` (from `info.json`, or the run's `report.json` for older folders) and refuses to
    merge folders labelled with different bands.
- **Checks by Claude:**
  - `tests.test_rules` 31 (4 new for v3.1), plus `test_subgoal_net` and `test_goal_policy`: 44 tests pass.
  - Smoke tests: vec engine 4 tuning scenes, proc engine 1 scene. Every block carries `rule_reach_d`, and
    "reached" advances fire (5 and 2).
  - `--save-latents` on 2 train scenes → `pack` (refuses c0-a alongside; alone it writes `type1_raw` /
    `box1_raw` and `rule_bands`) → `train_subgoal.load_dataset` loads it.
  - Emitted and state-only decisions differ on 3 of 555 rows.
- **Expected effect on O7's grasp idling** (to be measured in O8):
  - gripped below closure 0.85: fixed ("settled");
  - fingers blocked short of the calibrated posture, or the hand stopped within ~1 cm of the grasp pose:
    "converged" advances if d < 0.15, otherwise the watchdog backs off after 15 blocks;
  - closed but not lifting (pre_transport): the watchdog reopens.
  - Every grasp-phase stall is now bounded (3 or 15 blocks); whether the exit then succeeds is up to the
    policy.

## 5. Plan: closed-loop subgoal generator (approved 2026-12-05 ≈ 23:20 EST)

Full plan: `/home/xuguanyu/.claude/plans/keyframe-subgoals-pgoal-goal-cryptic-wreath-of-fb495d8c-03ff-4fd1-b0db-b5d70bd7fb69.md`.
Goal: a generator that sees only the current image latents, re-predicts every block, and lifts p-goal to at least
p-goal + every-80 without privileged information at test time.

| stage | content | gate before the next stage |
|---|---|---|
| 1 | Rule subgoaler (privileged) + subgoal image synthesis + identity test | on scripted states the rules reproduce labels.py's next keyframe: type agreement ≥ 95%, synthesized vs recorded keyframe latent median ≤ 0.05 and p90 ≤ 0.15 gap units (initial values, fixed after seeing the ±1-block jitter of real keyframes) |
| 2 | Rule oracle (p-goal + rule subgoals), tuned on train-split scenes | on val 900 clearly above p-goal + every-80 (pooled 3.04): this is the generator's ceiling |
| 3 | DAgger round 0 collection, driven by the rules | no errors; replay check |
| 4 | Simplified generator + offline diagnostics | clearly better than a nearest-neighbour baseline on val scenes; no strong overfitting |
| 5 | Closed loop p-goal + G0 | paired against N2/N2r and the rule oracle |
| 6 | DAgger rounds ≥ 1: driven by the generator, labelled by the rules, data aggregated | val 900 each round, until no further gain |

**Design (decisions in §6).**
- **Rules** (`assignment/training/subgoal/rules.py`, new). Run in the eval worker on privileged state every block.
  - Order = the controller's (height, −mass): short boxes first, as in the every-80 reference runs.
  - Keyframes = labels.py's 8 kept types per box: pre_descend, pre_close, pre_lift, pre_transport, pre_lower,
    pre_release, pre_retreat, pre_return. The output is the next two keyframes (g1, g2).
  - The phase is recomputed from the physical state every block (only short hysteresis), so the labels stay
    learnable from images; switching uses privileged completion conditions instead of latent distances.
    Release-type subgoals are issued only after the box touches its support; the place target follows the live top
    box, so a crooked placement no longer blocks the switch.
  - Failures: a dropped / slipped box becomes the active box again at its new pose (re-grasp); a failed grasp goes
    back to pre_descend / pre_close; a collapse re-applies the box order to the fallen boxes; the hand touching the
    tower with nothing held gets a raise subgoal (no re-descending onto it); boxes on the floor or tipped are
    skipped.
- **Synthesis S1** (the user's choice). Copy the live state into a scratch `MjData`, set the wrist and finger qpos
  (open profile, or the real closed-on-box posture taken per box spec from the scripted keyframes), place the held
  or placed box, and render it with the env's own renderer: same appearance as the observations, live state
  untouched, a few ms per render, re-rendered only when the spec changes.
- **Identity test** (`rules_check.py`): restore scripted states, compare rule type and synthesized latent with the
  recorded next keyframe. Guards against the label noise floor that sank the RRST oracle labels (0.52 gap).
- **Plumbing.** New kinds `rule` (subgoals from the rules) and `subgoal` (from the new network) in `evaluate.py`;
  `--rule-labels` computes rule labels under any kind and logs the driving subgoal's distance to them (a direct
  on-policy subgoal error); `--save-latents DIR` + `subgoal/pack.py` write the DAgger data (z, g1, g2 latents, rule
  types / boxes / event flags, qpos).
- **Simplified generator** (`subgoal_net.py`, `train_subgoal.py`; the legacy files stay). Since 2026-12-07 it
  predicts g1 only: last C latents → residual MLP → one 192-d residual, loss ‖ĝ1 − g1‖², no weights, no dropout
  (details under "Two parallel lines"). Best-val checkpoint; diagnostics: nearest-neighbour baseline, error by
  blocks-to-switch (the averaging suspicion), by novelty, train/val curves. Ablations: context 1 vs 3, width, data
  fraction 25 / 50 / 100%.
- **Settings.** Rules tuned on 100 train-split scenes from 220000, seed 0 (~8 min per run); val 900 only for the
  final oracle number. Collection with the deployment planner (p-goal, 16 candidates, rule g1 as the policy goal),
  train-split scenes from 230000, one sample seed per scene (changed 2026-12-07 from 2: more scenes for the same
  cost); 3,000 + 4,000 scenes.

**As implemented (2026-12-06; details in `docs/CLOSED_LOOP_SUBGOALS.md`).**
- The rules keep no phase memory: no retry counters or latched pointers. Recovery (drop, failed grasp, collapse,
  crooked placement) comes from re-evaluating the privileged state every block. Predicates are debounced (≥ 3 of
  the last 5 control steps); forward transitions are immediate, backward ones need 2 consecutive blocks. All
  thresholds are in `rules.Bands` (the R2 tuning knobs).
- **Rules v2 (2026-12-07; F8).** A tipped box resting on the table away from the tower is re-grasped after
  every upright box. Lost = on the floor, off the table, or tipped where it cannot be re-grasped (not resting on
  the table, or touching a tower box). A tipped box is handled at its height as it lies (size along the body
  axis closest to vertical): clearance, grasp posture (the `grasp_postures.json` entry for that height) and
  place height use it, and the synthesized place keyframes keep it on its side (`rules.rest_quat`).
  `--rule-bands '{"retry_tipped": false}'` skips tipped boxes again as v1 did (R2a–c); heights and place
  orientations stay v2's, so it equals v1 exactly only while no box lies on a side. Any `rules.Bands` field can be overridden per
  run with `--rule-bands JSON` (recorded in `report.json`).
- Rule events, for logging and flags only: drop, grasp_fail, collapse, misplaced, hand_tower, lost, tipped (new
  in v2: came to rest tipped where it can be re-grasped), stall (> 40 blocks with the same g1).
- S1 re-renders only when a spec changes: 0.6 ms per block, against 12 ms of physics per block.
- The planner for kinds `rule` / `subgoal` is `ExternalSubgoalAgent`. Config keys: `score` (`min` default, or
  `fwd`), `fwd_bonus`, `fwd_start`, `policy_goal_source` (`g1` default, or `g2`).

**Data folders and seed ranges.** All subgoal data lives under `dataset/subgoal/`.
- Tuning set: the first 100 train-split scenes from 220000 (seeds 220000–220121), sample seed 0. Its every-80
  reference goals go in `dataset/goals/scripted-train220k-100-every80/`.
- Round 0 (rule-driven), one sample seed per scene, each batch a separate `--save-latents` folder:
  - `c0-a`: 3,000 train scenes, seeds 230000–233787 (packed alone into `dataset/subgoal/c0`);
  - `c0-b`: 4,000 train scenes, seeds 233788–238728 (packed with c0-a into `dataset/subgoal/c0ab`).
- Round 1 (network-driven, rule-labelled): 3,000 train scenes, seeds 240000–243789, into `dataset/subgoal/c1-a`,
  packed with round 0 into `dataset/subgoal/c01`.
- Line F: teacher DART data from seeds 260000–261499; student data on the course BC scenes from 400000.
- The network's validation scenes are those with `labels.gen_split == 'val'`: about 10% of scenes (302 of c0-a's
  3,000).

**Experiments and status.** Order: R0 → R1 (gate) → R2-ref + R2 → C0 → T0 → E0 → round 1; R3 gives the val ceiling.
Commands for everything not yet run: "Two parallel lines" below.

| # | experiment | size | time | status |
|---|---|---|---|---|
| R0 | grasp postures from the scripted keyframes | `scripted-train-latents`, 1,464 episodes | ~1 s | done |
| R1 | identity test (gate) | gen-val episodes: 288 `scripted-train` + 672 `fail-allpos` | ~10 min | done, PASS |
| R2-ref | p-goal + every-80 + goal-fwd on the tuning set | goals for 100 scenes, then 100 episodes | ~2 + ~8 min | done |
| R2 | rule oracle tuning (rules v1): `min`/g1, `fwd`, policy goal g2 | 100 episodes per variant | ~8 min each | done (F7, F8) |
| R2d/e | rules v2 (tipped boxes re-grasped): `min`/g1 and policy goal g2 | 100 episodes each | ~8 min each | done (F9): ties v1 |
| R3 | rule oracle, R2d config (G-R3) | val 900 | ~65–70 min | not run |
| C0 | DAgger round 0 collection (G-C0a, G-C0b) | a 3,000 + b 4,000 scenes, one seed | 3.6 + 4.8 h | c0-a running since 2026-12-07 ≈ 16:25 EST |
| T0 | G0 (g1 only) + ablations (context, width, data fraction) | C0 | ~2–12 min each | after c0-a |
| E0 | p-goal + G0 closed loop, with rule labels | tuning 100 (G-E0t), then val 900 (G-E0v) | ~8 + ~70 min | after T0 |
| C1/T1/E1 | DAgger round 1 | 3,000 scenes, retrain, val 900 | ~3.6 h + 12 min + 70 min | after E0 |

**Options after R2 (2026-12-07 01:30 EST; Claude's proposal; evidence in F9).** Decided 2026-12-07 ≈ 16:00 EST:
train the generator now (line G) and make the expert 2× faster in free space (line F, from D1); the other options
are still open.
In failure-free runs the policy already finishes 92–100% of the time (44 / 46, 48 / 48), so each avoided failure is
close to one more full stack.
- **A. Rule tweaks.** Cheap: ~8 min per 100-episode run. Each depends only on what the images show, so a generator
  can learn it. Expected effect ≤ ~0.1 box each, inside the ±0.15–0.2 paired CI at 100 episodes. Screen them on
  the mechanism counts (grasp failures, tall drops per lift, 4th-placement step) and confirm the combination on
  300 episodes.
  - A1. **Policy goal by phase.** g1 while g1 is `pre_close` / `pre_lift`, g2 otherwise: g2's speed without its
    extra grasp failures. At deployment the agent must know the phase, so the generator needs a small
    contact-phase output, or the rules emit the policy goal as a third target.
  - A2. **Grip dwell.** Enter `pre_lift` only at the grasp pose or once the fingers have closed, not on the touch
    trigger (`closing`). Small code change.
  - A3. **Lower carry for tall boxes.** Clearance margin 0.06 → 0.04 m above the tower top: shorter falls (fewer
    boxes on their side) and less travel. Risk: sweeping the tower. Needs a `Bands` field; the margin is
    hard-coded in `Scene.clearance`.
  - Not proposed: a mm-level grasp-alignment gate (privileged and invisible, F9); more work on lying-box recovery
    (it fires late and rarely succeeds).
- **B. Policy retraining.** This is the main lever on failures, since the drops come from the policy's grip.
  - B1. **Save the executed actions during collection** (extend `--save-latents`). One rule-driven collection (C0)
    then trains both the generator and the policy.
  - B2. **Filtered self-imitation.** Fine-tune p-goal on its own rule-driven rollouts, keeping the successful
    pick-and-place segments, with rule g1 and hindsight goals, mixed with the course BC data. The privileged
    success labels are used only to choose training data. It uses the policy's own states and sharpens its good
    grasps: drops sit in the worst-aligned quartile.
  - B3. **Policy DAgger with the scripted controller as the expert.** Relabel the policy's own states with
    scripted actions (tall drops 0.02 per lift). The rules already recover the scripted phase from privileged
    state; the controller needs a start-from-phase entry. Largest potential, most code.
  - B4. **Cheapest offline check.** Fine-tune on scripted `nominal+recover` only, mixed with BC: does clean
    scripted grip transfer? F4's mixed run suggests it may not.
  - **Rule subgoals as training goals.** Relabelling the BC data with rule keyframes would not change the teacher's
    actions, which are the grip. S1 goals already look like real future frames (identity test 0.001 gap2), so
    the goal-distribution mismatch is small. Rule goals enter training naturally through B2 / B3, whose rollouts
    they drive.
  - Keep hindsight goals in the mix: the generator's subgoals will sometimes be off, and hindsight training is
    what lets the policy accept any reachable goal.
  - **Order.** Policy first, generator second: a new policy shifts the states the generator is trained on. With B1,
    C0 can run now and serve both; DAgger round 1 then runs with the new policy.
- **C. R3 now** (R2d's or R2e's config, a tie) to fix the ceiling number on val 900. Useful as a reference whatever
  else is chosen.
- **Update 2026-12-07 01:55 EST (F10; the user's goal: faster without losing precision).** Proposed order, awaiting
  the user's decision:
  - D0. **Causal check of the squeeze (8 min).** An oracle-only grip floor at deployment: during the rule's carry
    phases, add a fixed flexion offset to the finger targets. If tall drops fall sharply, the squeeze is the cause.
  - D1. **A better expert first** (privileged, no rendering, minutes per variant on 100+ scenes):
    - free-space speed K = 2 (F10);
    - shorter fixed waits (settle / release / close);
    - a larger squeeze margin, so the grip tolerates the student's errors.
    - Gate: full stack and tall drops per lift no worse than K = 1.
  - D2. **Distil scripted → visual p-goal directly, skipping the teacher.**
    - Data: `collect --source scripted` with perturbations (DART-style clean labels from `policy_targets.py`),
      then `render_encode`. ~75 min of physics + ~45 min of rendering per 6.4k episodes.
    - Training: `train_policy_gc --kf-data …` without `--cache` / `--latents` (scripted data only), with
      hindsight goals.
    - Removes the 50.5% teacher and the noisy labels, and keeps the expert's speed.
    - Risk: the world model and planner were trained on teacher-style actions; Stage-4 finetuning may be needed.
  - D3. **Make the squeeze observable to the student.** Feed it its own commanded joint targets, i.e. the
    integral of its own actions from the known reset: an efference copy. It is not a simulator sensor, but it is
    an input beyond the image, so it is the user's call under the course rules.
  - Then B2 / B3 on the new student (B3 with the same fast expert). The generator's DAgger rounds come last, with
    the final policy.

### Two parallel lines (2026-12-07 ≈ 16:00 EST, the user's decision)

The user's goals: G gives a first closed-loop generator result on the evening of 2026-12-07; F uses the
remaining compute for a policy that is faster without losing grasp precision. Most unfinished episodes run
out of time after one failure (F9).

**Line G: subgoal generator G0.**
- Collect rule-driven p-goal rollouts on train scenes with the R2d config (rules v2, `min` scoring, policy goal
  g1). Input: the current and the 2 previous block latents. Target: the rule's next subgoal latent g1 only.
- Network (`subgoal/subgoal_net.py`, schema `subgoal-net-v2`): residual MLP (context 3, width 1024, depth 4,
  16.9 M parameters at the defaults). Output g1_hat = z_now + head · z_std, head initialised at zero. No g2 head,
  no dropout, no loss weights.
- Loss: ‖ĝ1 − g1‖² in raw latent space. Validation by scene (`labels.gen_split`); `best.pt` = lowest val loss.
  The optimizer is fixed (AdamW, weight decay 0.01, 500 warmup steps, cosine). Knobs: `--context --width --depth
  --steps --batch --lr`, plus `--fraction` for the data curve.
- Removed from `train_subgoal.py`: the g2 term, format B (scripted keyframes, so T-pre no longer runs), `--weights`,
  `--drop`, `--exclude`, `--dropout`, `--weight-decay`, `--warmup`, `--patience`, `--compare`.
- `ExternalSubgoalAgent` accepts the g1-only net: g2 is absent, so `fwd` and `policy_goal_source: g2` fall back to
  g1.
- `pack` skips the `.tmp.npz` file a running collection is writing, so it can pack a folder mid-collection.
- One sample seed per scene (more scenes for the same cost). c0-a = 3,000 train scenes 230000–233787; c0-b = 4,000
  train scenes 233788–238728. Both stay below the round-1 range (240000+). About 8% of the scenes (302 of c0-a)
  are the generator's val split.
- Main comparison: the 100 tuning episodes (220000+, seed 0), paired with R2d (`rule2-tune-100-min`: 3.62 /
  3.35 / 56%) and R2-ref (`gfwd-pgoal-tune-100`: 3.00 / 2.38 / 33%). It is a debugging-size draw (§0, ±0.2–0.27).
  Then val 900, paired with N2 / N2r. R3 (the rule oracle on val 900) has never run; it gives the val ceiling.

**Line F: faster BC data (K = 2).**
- The course BC data are rollouts of the privileged teacher, which imitates the scripted controller (F10). The
  expert's speed therefore reaches the student only through the teacher.
- Pipeline: the scripted expert at K = 2 → DART data → retrain the teacher (same recipe, ~6 min) → teacher
  rollouts with the course noise → latents in the course format → p-goal with the unchanged recipe.
- K multiplies only the wrist step limits of clear / approach / transport / retreat. The contact phases (descend,
  close, lift, lower, release) and the fixed waits are untouched.
- Student data: same scenes as the course BC (from 400000) and the same noise law restricted to σ ≤ 0.04:
  `iid:0.005-0.04,log,z=0.165`. The course's σ ≤ 0.04 subset is 16.5% noise-free and log-uniform otherwise.
  12,000 scenes (all splits, like the course) give 9,606 train + 1,194 val episodes. The course gave about
  10.9k (20,000 × 0.607 × the train + val share).
- New code:
  - `data/scripted.py`: `speed=K` (`FREE_SPACE_LIMITS`, `free_space_step`);
  - `collect.py --speed`;
  - `scripts/evaluate_stack_bc.py --speed`, plus mean max / final and the median step of the 4th placement;
  - `python -m assignment.training.data.teacher` (the teacher cache CLI);
  - new `data/render_cache.py`: physics-only rollouts → `CACHE/index.json + actions.f32` and
    `LATENTS/latents.f16 + latents.json`, exactly the course `derived/` format, no frames stored, resumable.

**Checks by Claude (2026-12-07 16:00–16:20 EST; smoke sizes).**
- G end to end: `--kind rule --save-latents` (2 scenes) → `pack` → `train_subgoal` (200 steps) →
  `--kind subgoal --subgoal-net … --rule-labels --block-log --videos 1`. All run; "Driving subgoal vs rule g1" is
  printed. Unit tests: `tests.test_rules tests.test_subgoal_net tests.test_goal_policy` (28) and
  `tests.test_recording_v2` (9) pass.
- K = 1 identity: `free_space_step` reproduces the controller's wrist action (max |diff| 3e-8 over 566 free-space
  steps of a full episode). Default `speed=1` leaves the code path untouched.
- **F11. Scripted K = 2 keeps precision on more scenes** (privileged, no rendering, `evaluate_stack_bc --scripted`,
  48 train scenes from 260000):

  | K | full stack | mean max | 4th placement, median |
  |---|---|---|---|
  | 1 | 46 / 48 | 3.96 | 1446 |
  | 1.5 | 46 / 48 | 3.98 | 1262 |
  | 2 | 47 / 48 | 3.98 | 1195 (−251) |

  Val 8 scenes: 8 / 8 at both K, 1467 → 1204. Scene 260002 failed at K = 2 (two grasp failures on the 4th box)
  but not at K = 1, and the reverse happens elsewhere. K = 2 it is.
- F chain on tiny sizes runs end to end: collect K = 2 DART → teacher cache → `train_stack_bc` (400 steps) →
  `collect --source bc` → `render_cache` → `train_policy_gc --cache --latents` (40 steps).
- **`render_cache` reproduces the course data.** Course episode 0 (scene 400000) was re-collected with the
  original teacher under the course's episode id, so the noise draw is the same (σ = 0.0667).
  - The frame-0 latent matches the course latent (3e-5 gap2).
  - Action blocks are identical until frame 28. After that the trajectory drifts chaotically (another machine
    and library versions; the length is 383 vs 382). The format and the render → encode path are right.
- Rendering + encoding runs at ~790 frames/s (12k episodes ≈ 4.4 M frames ≈ 95 min).
- Reference, original teacher (`checkpoints/bc/step-050000.pt.eval-val-t4.json`, 200 val scenes): 3.155 max /
  2.81 final, 50.5% reach 4, 46.5% success, successful episodes end at step 1502 on average.

**Commands, line G.** Done: G-C0a (2026-12-07 16:45 → 20:41 EST), G-pack, G-T0, G-E0t (results in §3, F12). Their
commands are kept below until the next round reuses them. G-C0b is on hold. The data-fraction ablations show how
steep the data curve is; read them by decision accuracy at switches, not by the loss (F14). (Withdrawn
2026-12-10: "more data addresses the offline plateau, not the online gap". The offline plateau is the problem, F14.)

Proposed next (2026-12-07 21:40 EST, Claude, after F12), in this order:
```bash
# G-T0c ablation: context 1 (no motion cue: tests the copycat hypothesis of F12) (~10 min)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --context 1 --out checkpoints/subgoal/g0-c1
```
```bash
# G-E0tc p-goal + G0-c1 closed loop on the same 100 tuning episodes (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind subgoal --subgoal-net checkpoints/subgoal/g0-c1/best.pt \
  --rule-labels --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name subgoal-g0-c1-tune-100 2>&1 | tee planning_eval/subgoal-g0-c1-tune-100.out
```
```bash
# G-E0tc paired comparison: rule oracle, G0 (context 3), G0-c1
$PY -m assignment.training.planning.compare rule2-tune-100-min subgoal-g0-tune-100 subgoal-g0-c1-tune-100
```
- Judge G-E0tc on F12's mechanism counts, not only on max placed: the online share of d1 < 0.25 (`result.txt`),
  lifts of a non-target box (22% for G0) and long pre_descend stretches (54% of blocks for G0).
- Then G-C1 below (DAgger round 1) with the better of `g0` / `g0-c1`. That is the step that puts the net's own
  states, labelled by the rules, into the training set.
```bash
# G-C0a rule-driven p-goal (R2d config) on 3,000 train scenes 230000–233787, one sample seed, saving per-block latents and rule labels (~3.6 h with the GPU to itself, more while line F runs)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 230000 --scenes 3000 --sample-seeds 0 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c0-a --run-name rule-c0-a 2>&1 | tee planning_eval/rule-c0-a.out
```
```bash
# G-pack flat training set from c0-a (also works while c0-a is still collecting: it takes the finished episodes)
$PY -m assignment.training.subgoal.pack dataset/subgoal/c0-a --out dataset/subgoal/c0
```
```bash
# G-T0 G0: g1-only MLP, plain L2, defaults (context 3, width 1024, depth 4, 20k steps, batch 4096); best-val checkpoint (~12 min)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --out checkpoints/subgoal/g0
```
```bash
# G-T0 train / val curves of every subgoal net (gen_ratio = val / train loss; err1_med vs nn_err1_med = model vs nearest-neighbour baseline)
tensorboard --logdir checkpoints/subgoal
```
```bash
# G-E0t p-goal + G0 closed loop on the 100 tuning episodes, the R2d config with the network instead of the rules; rule labels give the online subgoal error (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind subgoal --subgoal-net checkpoints/subgoal/g0/best.pt \
  --rule-labels --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name subgoal-g0-tune-100 2>&1 | tee planning_eval/subgoal-g0-tune-100.out
```
```bash
# G-E0t paired comparison on the same 100 episodes: every-80 reference, rule oracle R2d, G0 (max placed)
$PY -m assignment.training.planning.compare gfwd-pgoal-tune-100 rule2-tune-100-min subgoal-g0-tune-100
```
```bash
# G-E0t the same pairing on boxes still stacked at the end
$PY -m assignment.training.planning.compare gfwd-pgoal-tune-100 rule2-tune-100-min subgoal-g0-tune-100 --metric final_count
```
```bash
# G-E0t where first failures happen and how often each recovers
$PY -m assignment.training.subgoal.failure_table gfwd-pgoal-tune-100 rule2-tune-100-min subgoal-g0-tune-100
```
- Read "Driving subgoal vs rule g1" in `planning_eval/subgoal-g0-tune-100/result.txt` next to T0's offline
  val `err1_med`. A much larger online error means on-policy drift (what DAgger round 1 fixes).

```bash
# G-C0b more round-0 data: the next 4,000 train scenes 233788–238728, one sample seed (~4.8 h); run after c0-a
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 233788 --scenes 4000 --sample-seeds 0 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c0-b --run-name rule-c0-b 2>&1 | tee planning_eval/rule-c0-b.out
```
```bash
# G-pack c0-a + c0-b into one training set
$PY -m assignment.training.subgoal.pack dataset/subgoal/c0-a dataset/subgoal/c0-b --out dataset/subgoal/c0ab
```
```bash
# G-T0b G0 on 7,000 scenes (same defaults)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0ab --out checkpoints/subgoal/g0ab
```
```bash
# G-R3 rule oracle on the val benchmark (900 episodes, ~65-70 min): the ceiling that the val numbers of G0 are read against
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule-oracle-900 2>&1 | tee planning_eval/rule-oracle-900.out
```
```bash
# G-E0v p-goal + the best G0 on the val benchmark (900 episodes, ~70 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind subgoal --subgoal-net checkpoints/subgoal/g0/best.pt \
  --rule-labels --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name subgoal-g0-900 2>&1 | tee planning_eval/subgoal-g0-900.out
```
```bash
# G-E0v paired comparison against both p-goal + every-80 replicates and the rule oracle
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-cond-900-repro rule-oracle-900 subgoal-g0-900
```

```bash
# G-T0 ablation: context 1 (current latent only) instead of 3
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --context 1 --out checkpoints/subgoal/g0-c1
```
```bash
# G-T0 ablation: width 512 (~4 min)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --width 512 --out checkpoints/subgoal/g0-w512
```
```bash
# G-T0 ablation: 25% of the training scenes (does more data reduce the val / train gap?)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --fraction 0.25 --out checkpoints/subgoal/g0-f25
```
```bash
# G-T0 ablation: 50% of the training scenes
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --fraction 0.5 --out checkpoints/subgoal/g0-f50
```
- Each training run writes `train.log`, `metrics.json`, `curves.png` and `tb/`. Use `best.pt` in the planner.

DAgger round 1 (if line F gives a better policy first, round 1 should run with that policy):
```bash
# G-C1 DAgger round 1: G0 (or G0-c1, whichever G-E0tc favours) drives p-goal on 3,000 new train scenes 240000–243789, one sample seed; the rules label every block (~4-5 h: net-driven episodes rarely end early)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind subgoal --subgoal-net checkpoints/subgoal/g0/best.pt \
  --split train --start-seed 240000 --scenes 3000 --sample-seeds 0 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c1-a --run-name subgoal-c1-a 2>&1 | tee planning_eval/subgoal-c1-a.out
```
```bash
# G-C1 aggregate round 0 and round 1 into one training set
$PY -m assignment.training.subgoal.pack dataset/subgoal/c0-a dataset/subgoal/c1-a --out dataset/subgoal/c01
```
```bash
# G-T1 G1 on the aggregated data (add --context 1 if G-E0tc favours it; shown: defaults)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c01 --out checkpoints/subgoal/g1
```
```bash
# G-E1 p-goal + G1 closed loop on the val benchmark (~70 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind subgoal --subgoal-net checkpoints/subgoal/g1/best.pt \
  --rule-labels --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name subgoal-g1-900 2>&1 | tee planning_eval/subgoal-g1-900.out
```
```bash
# G-E1 paired comparison: G1 against G0, both p-goal replicates and the rule oracle
$PY -m assignment.training.planning.compare subgoal-g0-900 gfwd-pgoal-cond-900 gfwd-pgoal-cond-900-repro rule-oracle-900 subgoal-g1-900
```

**Commands, line F** (in order; each step needs the previous one's output). Use fewer workers while line G
collects: it already runs 16 env processes on the 24 cores.
```bash
# F1 DART data from the 2x free-space scripted expert: seeds 260000-261499 (--scenes counts seeds; ~1,190 train scenes) x the course teacher's 3 conditions (clean, small iid noise, per-dimension noise at the old teacher's error level), physics only (~3,600 episodes, ~4.5 M steps like the old teacher's 4.47 M, ~1.2 h with 12 workers)
$PY -m assignment.training.data.collect --out dataset/bc-fast2/dart --source scripted --speed 2 --no-render \
  --conditions 'nominal+recover' 'iid:0.01-0.05+recover' 'iid:0.7-1.3,v=checkpoints/bc/dart_noise.json+recover' \
  --scenes 1500 --start-seed 260000 --split train --workers 12 2>&1 | tee dataset/bc-fast2-dart.collect.out
```
```bash
# F2 teacher training cache: privileged features + clean scripted actions (DART labels) of every episode (~5 min)
$PY -m assignment.training.data.teacher --data dataset/bc-fast2/dart --out dataset/bc-fast2/teacher-cache --workers 16
```
```bash
# F3 teacher: the original recipe (chunk 10, execute 5, width 1024, depth 4, 100k steps, batch 4096, 5% scene holdout) (~6 min)
$PY scripts/train_stack_bc.py --cache dataset/bc-fast2/teacher-cache --out checkpoints/bc-fast2 \
  --steps 100000 --save-every 25000 2>&1 | tee checkpoints/bc-fast2.train.out
```
```bash
# F4a gate: the new teacher on 200 val scenes, 4 boxes, full horizon, privileged (~5 min)
$PY scripts/evaluate_stack_bc.py checkpoints/bc-fast2/model.pt --scenes 200 --target-count 4 --horizon 1795 \
  --workers 16 --out checkpoints/bc-fast2/model.pt.eval-val-t4.json
```
```bash
# F4b the original teacher on the same 200 scenes and this machine (reference; its stored file says 3.155 max / 50.5% reach 4)
$PY scripts/evaluate_stack_bc.py checkpoints/bc/step-050000.pt --scenes 200 --target-count 4 --horizon 1795 \
  --workers 16 --out checkpoints/bc/step-050000.pt.eval-val-t4-rerun.json
```
- Gate: the new teacher's mean max placed and "reach 4" are no worse than the original's (paired by scene),
  and its successful episodes end ≈ 200–250 steps earlier. If it is worse, check `checkpoints/bc-fast2/train-log.json`
  (val_mse vs the old 0.00173) before going on.
```bash
# F5 student data: new-teacher rollouts on the course BC scenes (12,000 scenes from 400000, all splits like the course), the course noise law restricted to sigma <= 0.04, physics only (~4-5 h with 12 workers)
$PY -m assignment.training.data.collect --out dataset/bc-fast2/rollouts --source bc --checkpoints checkpoints/bc-fast2/model.pt \
  --execute 5 --stop-count 4 --max-steps 1795 --no-render --conditions 'iid:0.005-0.04,log,z=0.165' \
  --scenes 12000 --start-seed 400000 --workers 12 2>&1 | tee dataset/bc-fast2-rollouts.collect.out
```
```bash
# F6 render + encode every block frame with the frozen smwm-c3 encoder into the course cache format (~95 min, one GPU process; rerun to resume)
$PY -m assignment.training.data.render_cache --data dataset/bc-fast2/rollouts \
  --cache dataset/bc-fast2/cache --latents dataset/bc-fast2/latents-smwm-c3 2>&1 | tee dataset/bc-fast2-render.out
```
```bash
# F7 p-goal-fast2: the p-goal recipe unchanged (sigma <= 0.04, hindsight goals, goal dropout 0.3, 200k steps, course normalization) on the new data (~5.5-6 h alone)
$PY -m assignment.training.training.train_policy_gc --out checkpoints/policy/p-goal-fast2 \
  --cache dataset/bc-fast2/cache --latents dataset/bc-fast2/latents-smwm-c3 2>&1 | tee checkpoints/policy/p-goal-fast2.out
```
```bash
# F7 curves
tensorboard --logdir checkpoints/policy
```
```bash
# F8a p-goal-fast2 with the rule oracle on the tuning set (R2d config): pairs with R2d for the effect of speed alone (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal-fast2/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule2-fast2-tune-100-min 2>&1 | tee planning_eval/rule2-fast2-tune-100-min.out
```
```bash
# F8a paired comparison with R2d (same rules, same episodes, original p-goal)
$PY -m assignment.training.planning.compare rule2-tune-100-min rule2-fast2-tune-100-min
```
```bash
# F8b p-goal-fast2 on the every-80 subgoals, val benchmark (N2 recipe, ~65 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal-fast2/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind goal-fwd \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name gfwd-pgoal-fast2-cond-900 2>&1 | tee planning_eval/gfwd-pgoal-fast2-cond-900.out
```
```bash
# F8b paired comparison against both p-goal replicates
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-cond-900-repro gfwd-pgoal-fast2-cond-900
```
- Watch in F8: the 4th-placement step (should move ≈ 250 steps earlier), tall drops per lift (must not rise) and
  recovery after a first failure (should rise with the extra slack).
- Risk: the world model was trained on teacher-speed actions. 2× free-space steps (0.67 in normalized units)
  sit inside the noisy data's range, but the 16-step predictions may be less accurate in transport.

**Status (2026-12-07 01:55 EST).**
- New, uncommitted: `planning/evaluate.py --log-fingers` (with `--block-log`, each row also gets the finger joint
  positions and the commanded finger targets; off by default).
- Diagnostic run by Claude: `planning_eval/fingers-tune-24-min`, 24 tuning scenes with the R2d config:
  3.75 max / 3.58 final / 71%. The squeeze analysis in F10 comes from it.
- The scripted speed and squeeze tests in F10 are one-off scripts (not kept): `ScriptedStackPolicy(recovery=True)`
  with the saturated free-space wrist steps scaled by K.

**Status (2026-12-07 00:40 EST).** Stage 1–6 code is committed (`6976ee7`). Rules v2 (F8) is uncommitted:
`subgoal/rules.py` (tipped boxes, `Bands.retry_tipped`, `Bands.from_dict`, `rest_quat`), `planning/evaluate.py`
(`--rule-bands`), `tests/test_rules.py` (4 new tests), new `subgoal/end_states.py`, `docs/CLOSED_LOOP_SUBGOALS.md`.
Smoke tests by Claude (2026-12-07 00:30–00:40):
- `python -m unittest tests.test_rules tests.test_subgoal_net tests.test_goal_policy`: all pass (15 + 14 tests).
- `rules_check --limit 40 --no-latents`, v1 vs v2 on the same 40 gen-val episodes: type agreement 0.976 → 0.978,
  post-failure 0.831 → 0.928 (the scripted recovery also retries tipped boxes). The gate line prints FAIL only
  because `--no-latents` skips the latent checks.
- `--kind rule` on 4 tuning scenes (220000–220004): in 220003 the tall box 3 slipped at step 920 and came to rest on
  its side; the rule placed the upright box 2 first, then re-grasped box 3 (step 1430–1585) and set it on the
  tower on its side (step 1730): 4 placed. The video's SUBGOAL row shows the lying box at pre_descend,
  pre_lower and pre_retreat. `--rule-bands '{"retry_tipped": false}'` runs and is recorded in `report.json`.

**Status (2026-12-06 00:05 EST).** All stage 1–6 code has landed. It is uncommitted on `keyframe-subgoals`:
- new: `subgoal/rules.py`, `grasp_postures.py`, `rules_check.py`, `pack.py`, `subgoal_net.py`, `train_subgoal.py`,
  `tests/test_rules.py`, `tests/test_subgoal_net.py`, `docs/CLOSED_LOOP_SUBGOALS.md`;
- modified: `planning/evaluate.py`, `agent.py`, `vec.py`.

Nothing is running. Smoke tests by Claude (sizes far too small for any conclusion):
- **Unit tests.** `python -m unittest tests.test_rules tests.test_subgoal_net` passes, as do
  `tests.test_goal_policy` and the `test_keyframes` functions.
- **Identity test** on 3 nominal gen-val episodes:
  - S1 g1 vs the recorded keyframe latent: median 0.001, p90 0.009 gap2;
  - natural ±1-block jitter: median 0.004, p90 0.046;
  - current frame as the goal: median 0.361.
- **Type agreement.** 0.976 on all 36 nominal gen-val episodes (8,214 blocks); the misses sit 1–2 blocks before
  a phase boundary. Post-failure agreement is low by design: the rules retry at once, while the scripted
  controller first moves away. The R1 gate is therefore judged on `nominal+recover`.
- **Bit-neutral.** `--rule-labels` does not change goal-fwd under `--msaa 2` (0 of 160 blocks differ). Gate 0: the
  synthesized render of an unmodified state is pixel-identical to the observation.
- **End to end** (2026-12-06 ≈ 00:00 EST):
  1. `--kind rule --save-latents` on 2 + 2 train scenes (the second pair in the network's val split);
  2. `pack` of the two folders (320 rows, train / val split correct);
  3. `train_subgoal`, 200 steps;
  4. `--kind subgoal --subgoal-net …/best.pt --rule-labels --block-log --videos 1`, on both the vec and proc
     engines.

  All four steps run. `result.txt` prints the online subgoal error ("Driving subgoal vs rule g1"), flags bit2
  (network-driven) is set in the saved latents, and the video's SUBGOAL row shows the synthesized rule keyframe.
- **Every-80 on train scenes.** `planning.goals --split train` + goal-fwd run on 4 train scenes (8 s for the goals).

### Rule variants without privileged choices (2026-12-10 ≈ 17:20 EST; F15–F18)

The user's go-ahead (2026-12-10): validate on the tuning set first. All four runs use the 100 tuning episodes (train
scenes from 220000, sample seed 0) and the R2d config. Each takes ~8 min with the GPU to itself. Reference runs
already exist: R2d `rule2-tune-100-min` (3.62 / 3.35 / 56%) and R2-ref `gfwd-pgoal-tune-100` (every-80: 3.00 /
2.38 / 33%). Reboot once beforehand: since the 15:35 driver update, gnome-shell still runs the old libraries.

```bash
# O1 rules v2 (kf8), next box = nearest with ties to -y instead of (height, -mass): only the box order differs from R2d (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"order": "nearest"}' \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule3-tune-100-nearest 2>&1 | tee planning_eval/rule3-tune-100-nearest.out
```
```bash
# O2 rules v2 (kf8), next box = short boxes first, then nearest (keeps the controller's height key, drops mass) (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"order": "short_nearest"}' \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule3-tune-100-shortnear 2>&1 | tee planning_eval/rule3-tune-100-shortnear.out
```
```bash
# O3 pp4: approach, grasp (box lifted 3 cm), carry, place (box on the tower, hand open and raised 4 cm); next box = nearest (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"design": "pp4", "order": "nearest"}' \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule3-tune-100-pp4 2>&1 | tee planning_eval/rule3-tune-100-pp4.out
```
```bash
# O4 pp2: grasp and place keyframes only; next box = nearest (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"design": "pp2", "order": "nearest"}' \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule3-tune-100-pp2 2>&1 | tee planning_eval/rule3-tune-100-pp2.out
```
```bash
# O-cmp paired comparison of max placed against R2d on the same 100 episodes
$PY -m assignment.training.planning.compare rule2-tune-100-min rule3-tune-100-nearest rule3-tune-100-shortnear rule3-tune-100-pp4 rule3-tune-100-pp2
```
```bash
# O-cmp the same pairing on boxes still stacked at the end
$PY -m assignment.training.planning.compare rule2-tune-100-min rule3-tune-100-nearest rule3-tune-100-shortnear rule3-tune-100-pp4 rule3-tune-100-pp2 --metric final_count
```
```bash
# O-cmp where first failures happen and how often each run recovers
$PY -m assignment.training.subgoal.failure_table rule2-tune-100-min rule3-tune-100-nearest rule3-tune-100-shortnear rule3-tune-100-pp4 rule3-tune-100-pp2
```
- What to read:
  - O1 vs R2d: does dropping mass order cost placement ability?
  - O2 vs O1: is the height key worth keeping?
  - O3 / O4 vs O1: grasp failures per attempt, drops near the tower, and rule `stall` events in `report.json`.
    These are the shortcuts F18 predicts: lifting without the box, releasing early.
- 100 episodes are a debugging-size draw (±0.15–0.27 paired CI, §0). Treat differences below ~0.2 as unresolved.
- **Results (2026-12-10 ≈ 18:00 EST, the user's runs): §3 table and F19.** O2 ties R2d. O1, O3 and O4 lose
  1.1–1.3, mostly because nearest picks tall boxes first, which the policy never saw. O3 / O4 confound order and
  design.

Next (Claude's proposal after F19, 2026-12-10 ≈ 18:30 EST): the keyframe designs again, under the order the policy
knows, against O2.
```bash
# O5 pp4 (approach, grasp = box lifted 3 cm, carry, place = box on the tower, hand open and raised) with short boxes first, then nearest (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"design": "pp4", "order": "short_nearest"}' \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule3-tune-100-pp4-short 2>&1 | tee planning_eval/rule3-tune-100-pp4-short.out
```
```bash
# O6 pp2 (grasp and place only) with short boxes first, then nearest (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"design": "pp2", "order": "short_nearest"}' \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule3-tune-100-pp2-short 2>&1 | tee planning_eval/rule3-tune-100-pp2-short.out
```
```bash
# O-cmp2 paired comparison of max placed against O2 (same order, kf8)
$PY -m assignment.training.planning.compare rule3-tune-100-shortnear rule3-tune-100-pp4-short rule3-tune-100-pp2-short
```
```bash
# O-cmp2 the same pairing on boxes still stacked at the end
$PY -m assignment.training.planning.compare rule3-tune-100-shortnear rule3-tune-100-pp4-short rule3-tune-100-pp2-short --metric final_count
```

### Rules v3 oracle check (2026-12-10 ≈ 20:15 EST; F20, F21)

Kept configuration (O2): kf8 with `order: short_nearest`. v3 changes only the switch tests. Reference: O2
`rule3-tune-100-shortnear` (3.66 / 3.41 / 58%). What to read:
- the task metric must not drop;
- idle stretches (hand < 3 mm per block for ≥ 20 blocks under one rule target; O2: ~650 blocks) should fall;
- grasp failures per attempt and drops per lift (O2: 0.05 / 0.07 and 0.09 / 0.23, short / tall).

```bash
# O7 rules v3 (kf8 switches on geometry and finger closure) with short boxes first, then nearest (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"order": "short_nearest", "switching": "v3"}' \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule4-tune-100-v3 2>&1 | tee planning_eval/rule4-tune-100-v3.out
```
```bash
# O7-cmp paired comparison of max placed against O2 (same order, v2 switches)
$PY -m assignment.training.planning.compare rule3-tune-100-shortnear rule4-tune-100-v3
```
```bash
# O7-cmp the same pairing on boxes still stacked at the end
$PY -m assignment.training.planning.compare rule3-tune-100-shortnear rule4-tune-100-v3 --metric final_count
```
```bash
# O7-cmp where first failures happen and how often each run recovers
$PY -m assignment.training.subgoal.failure_table rule3-tune-100-shortnear rule4-tune-100-v3
```

**After O7, if it keeps O2's level (2026-12-10 ≈ 20:40 EST; the user's plan): collect with v3, then train two
generators.**
- Two generators on the same data: (A) plain L2 on g1; (B) classify the decision first, then regress g1 for
  that decision.
- The collection needs no code change. The latents' `info.json` does not record `rule_bands`, but its `run`
  field points to the run's `report.json`, which does.
- Scenes (changed 2026-12-10 ≈ 20:50 EST after the user asked why new seeds): the same 3,000 train scenes as
  c0-a (230000–233787).
  - Train-split scenes are i.i.d., and c2 will never be pooled with c0: their labels differ. So new seeds buy
    nothing.
  - The same scenes make G0 and the new generators directly comparable. The scene-level val split
    (`labels.gen_split`, a hash of the seed) gives the same 302 val scenes, and only the labels and the driving
    rule differ.
  - Training data must still stay off the tuning set (220000–220121) and the val benchmark (100000+).
Run O8 first; C2a uses v3.1 if O8 keeps O2's level (changed 2026-12-10 ≈ 22:30 EST, F24).
```bash
# O8 rules v3.1 (v3 + latent progress: reached / converged advance, watchdog back-off) with short boxes first, then nearest (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"order": "short_nearest", "switching": "v3.1"}' \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule4-tune-100-v31 2>&1 | tee planning_eval/rule4-tune-100-v31.out
```
```bash
# O8-cmp paired comparison of max placed against O2 (v2 switches) and O7 (v3)
$PY -m assignment.training.planning.compare rule3-tune-100-shortnear rule4-tune-100-v3 rule4-tune-100-v31
```
```bash
# O8-cmp the same pairing on boxes still stacked at the end
$PY -m assignment.training.planning.compare rule3-tune-100-shortnear rule4-tune-100-v3 rule4-tune-100-v31 --metric final_count
```
```bash
# C2a rules v3.1 oracle (kf8, short boxes first then nearest, v3.1 switches) on c0-a's 3,000 train scenes 230000–233787, one sample seed, saving per-block latents, rule labels and the state-only decision (~3.6 h with the GPU to itself)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule --rule-bands '{"order": "short_nearest", "switching": "v3.1"}' \
  --split train --start-seed 230000 --scenes 3000 --sample-seeds 0 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c2-a --run-name rule4-c2-a 2>&1 | tee planning_eval/rule4-c2-a.out
```
```bash
# C2-pack flat training set from c2-a (works mid-collection too: it takes the finished episodes)
$PY -m assignment.training.subgoal.pack dataset/subgoal/c2-a --out dataset/subgoal/c2
```
- **Code still to write (Claude, during the collection; not started):**
  1. `pack`: record and check `rule_bands`, so folders with different labels are never merged.
  2. Decision labels: 20 classes. pre_descend / pre_close / pre_lift × the target box's place (its starting
     slot 0–3 while it sits there, 4 = off its slot) = 15, plus the 5 carry / place types (target = the box in
     the hand or just placed) = 5. Targets are defined by position, not by box identity, which z barely
     carries (F15). Computed from type1, box1 and the stored qpos.
  3. Inputs: optional z_0 (the episode's first frame) besides the last 3 latents (F20: +8 pp on the box
     choice).
  4. Model B: a classifier network (cross-entropy) and a class-conditioned g1 regressor (L2, trained on the
     true class). Two networks, two losses, no weight between them. A uses the same inputs and trunk without
     the class.
  5. `train_subgoal` log, one line per eval:
     - train / val loss (gap2);
     - decision accuracy on all frames and at switches, train and val, for the final latent (nearest label of
       the episode, comparable between A and B);
     - B's class accuracy;
     - valid box choice (the right height class).
     - The hold and 1-NN baselines are printed once at the start; the tables go to TensorBoard only.
     - best.pt = the best val decision accuracy at switches.
  6. Agent (`ExternalSubgoalAgent`):
     - keeps z_0 and loads either kind;
     - for B, hysteresis per episode: a backward change of the class needs 2 consecutive blocks, as in the
       rule;
     - logs the chosen class in the block log.
  7. Tests and smoke runs (a few hundred training steps; 2 scenes closed loop).

## 6. Decisions log
- **2026-12-03 → 12-04.** Keyframe generators v1 → v2 (drop the two midpoints, second head) → v2-10t; all tie e9 with
  the course policy.
- **2026-12-03 (user).** The planning-track rule to use the provided every-80 subgoals is not binding: a learned
  generator may replace them (generator training on train-split scenes only).
- **2026-12-04 (user).** Main line = goal-conditioned policy (goal dropout + CFG); failure interventions re-collected
  at every placement (`fail-allpos`, new mode `miss_grasp`).
- **2026-12-04 23:35 EST (user).** Goal conditioning made the policy clearly better; the subgoal images are not a
  confound, since e9 used them too.
- **2026-12-05 01:00 EST (user).** Overnight: train p-goal-fail-clean and settle the contamination question at 900
  episodes. Done 01:02 → 10:03 EST (F4).
- **2026-12-05 11:30 EST (user).** The generator's design is muddled: only the next and next-after latents are needed;
  the extra outputs and the 0.2 / 0.5 weights were never ablated.
- **2026-12-05 12:31 EST (user).** Replicate of N2 started (N2r; result: tie, §1).
- **2026-12-05 ≈ 23:00 EST (user).**
  - The main gain is p-goal with the every-80 subgoals; failure-recovery data in the policy has no significant effect
    → **p-goal is the default policy from now on**.
  - The remaining failures come from the static subgoals being open loop (§1 item 3).
  - The generator erased the gain for the four reasons in §1 item 5.
  - Plan: **simplified network** (next two subgoal latents, clean L2, no other targets, no loss hyperparameters) +
    **DAgger** (p-goal guided by hand-written privileged rule subgoals rewritten from the scripted controller, with
    failure detection and recovery subgoals; rules tuned until p-goal performs well with them; coverage at the scale
    of the policy data).
  - Outdated material was removed from this memo on the user's instruction (old options 1–4, the overnight queue
    commands, the old list of planned ideas).
- **2026-12-05 ≈ 23:20 EST (user, plan approval).** Subgoal images by kinematic synthesis (S1) rather than a cloned
  scripted rollout (S2, 1–3 s per refresh in a synchronous loop); rules tuned on train-split scenes; DAgger collection
  with the deployment planner (16 candidates).
- **2026-12-07 ≈ 00:20 EST (user).** From the R2c videos: most unfinished episodes come from a tall box that slips and
  tips over, after which the rules give up on it. Confirmed in the block logs (F8). Change: a tipped box still on
  the table and not on the tower is re-grasped while time remains (rules v2; upright boxes first). No time gate
  is in the rule: labels must depend only on what the images show, so the generator can learn them.
- **2026-12-07 ≈ 01:00 EST (user).** R2d / R2e done.
  - From the videos, the remaining unfinished episodes either run normally but too slowly (the last box misses
    the deadline) or fail to repair a collapse, in both cases for lack of time. The episode fits a failure-free
    run, not a recovery, and the policy still causes failures.
  - Questions: can rules alone make the policy fail less, can retraining the policy, and should the policy be
    trained on rule subgoals instead of hindsight goals?
  - Reminder: the rules are privileged; a generator must later predict their subgoals.
  - Analysis: F9; options A / B / C in §5. Decision pending.
- **2026-12-07 ≈ 01:40 EST (user).**
  - Asked how B1–B3 improve the policy, and whether the pasted two-stage distillation picture of the course
    pipeline is right.
  - Asked whether p-goal can skip the teacher and learn from scripted labels directly, and whether the teacher's
    50% caps the policy.
  - Goal: a faster policy with the same or better precision.
  - Analysis: F10; plan D0–D3 in §5. Decision pending.
- **2026-12-07 ≈ 16:00 EST (user).**
  - Train the subgoal generator now, the last piece of this branch, even though p-goal + rule oracle succeeds
    only ~60%: does a generator that sees only latents keep the oracle's performance (≈ 3.6 max / 3.35 final,
    R2d)?
  - Data: rule-driven p-goal on train scenes, as much as possible without touching the test scenes. Input: the
    current and a few past latents. Target: the next subgoal latent only (R2d: g1, `min` scoring).
  - Network: a plain MLP with L2 and as few hyperparameters as possible; trim the existing code. Aim for a first
    result on the evening of 2026-12-07.
  - In parallel: most unfinished episodes fail with no time left to recover, because the policy is as slow as the
    scripted expert. Make the BC data's carry 2× faster without changing grasp precision (F10), and retrain the
    policy. The two lines share the machine.
  - Implemented as §5 "Two parallel lines". Claude's choice for F: keep the course pipeline (scripted → DART
    teacher → teacher rollouts) and change only the expert's free-space speed. Distilling the scripted
    controller directly (D2) would also change the grip.
- **2026-12-07 ≈ 21:00 EST (user).** G-C0a, G-T0 and G-E0t are done. The user's reading:
  - the training curve looks like severe overfitting;
  - after a placement the hand often stays still for a long time (scene 220000, video 1:16–2:03). The user
    suspects the net never learned cleanly when to switch and keeps re-predicting the place frame, although
    without failures each keyframe occurs once per box;
  - the hand sometimes ignores the subgoal (rendering, or something else).
  - Questions: overfitting? more data? is the task learnable? how to judge subgoal quality?
  - Analysis in F12: the overfitting is real past step 3000 but not what fails. The stall is a rule deadlock that
    the net reproduces faithfully. The main failure is the next-box choice under the net's own states. The
    video's SUBGOAL image is the rule label, not the net's subgoal. Proposed next: G-T0c / G-E0tc, then DAgger
    round 1 (§5).
- **2026-12-07 ≈ 21:15 EST (user).** The val-loss plateau is a question of its own, not to be mixed with the
  closed loop.
  - The user's points: val loss barely falls; "92% within reach" means nothing; the model memorizes and is not
    smooth, so a state slightly off the training data gives a very different latent; there is no regularizer;
    the evaluation flattered the result.
  - Analysis in F13 (inference-only checks). The memorization, the lookup-level generalization and the missing
    regularizer are confirmed. In addition, about half of the val loss is a label-noise floor from the rule
    definition (switch moments, next box).
- **2026-12-10 ≈ 15:00 EST (user).** Review of G0.
  - The user's position: the dataset looks very noisy (similar features → many subgoals), and G0 is basically
    unusable. Any note saying "G0 learned well offline and fails only from closed-loop error" is wrong; the
    evaluation metrics are misleading.
  - The user's hypotheses: (1) too little data; (2) too few input features (no z_t−1, z_t−2, … or full history);
    (3) too simple an architecture.
  - Asked for: the simplest direct cause, a more direct metric, and a readable training log.
  - Analysis in F14. G0 fails the decisions offline: 81.5% at switches, 69–73% on the mass-ordered next box,
    (the same day F15 showed the latent barely encodes colour; "even when the boxes differ plainly in colour"
    was withdrawn). Capacity is not the limit (train 99.9%). History is already 3
    latents and the main error needs none. The limit is the few decision examples among many easy frames.
    F12's and F13's offline readings are corrected in place.
- **2026-12-10 ≈ 15:40 EST (user).**
  - Challenged "colour is plainly visible": does the latent encode colour at all? Asked for the main cause, the
    fix, and how subgoal prediction is usually formulated.
  - Asked to fix the GPU first. Cause: the 09:41 boot ran kernel 7.0.0-48 without its nvidia module package (kept
    back again). unattended-upgrades installed it at 15:35, together with driver 595.112.07, and CUDA works since
    15:37. gnome-shell still holds the old 595.99.02 libraries: reboot once for the display.
  - F15: the user was right; the mass-ordered next box is barely decodable from z.
- **2026-12-10 ≈ 16:20 EST (user).** Proposal: simplify the keyframes to two decisions per box: grasp the table box
  nearest the hand (hand on it, fingers just closed), or place the held box on the tower (box resting on it,
  fingers just opened). Drop the controller's height / mass order. Keep per-block prediction for failures. The
  open question is the switch between the grasp and place subgoals (the post-placement stall in the videos).
  Analysis in F17.
- **2026-12-10 ≈ 16:50 EST (user).** Agreed with F17's keyframe placement and mode margins.
  - Asked how far apart, in the latent, "box on the tower, hand open and raised" is from "released early at
    that height", and "lifted in the hand" from "the gesture without the box". Would the planner's score open a
    shortcut?
  - Asked how to break the next-box tie without invisible information.
  - Asked for validation commands after those two. Answers in F18. Commands O1–O4 in §5.
- **2026-12-10 ≈ 18:00 EST (user).** O1–O4 done; only O2 reaches R2d's level. Asked what exactly each
  configuration is and how they differ. Analysis in F19 (results in §3).
- **2026-12-10 ≈ 19:00 EST (user).** O5 / O6 done; kf8 is the most precise, so kf8 stays, with order
  `short_nearest`. The new labels depend only on what the latent sees (how well height is seen was still open:
  F20). Asked how kf8's subgoal switching and stalls get solved. Analysis and proposal in F20.
- **2026-12-10 ≈ 19:45 EST (user).** Implement rules v3 (F20 items 1–2). Done (F21); O7 command in §5.
- **2026-12-10 ≈ 20:40 EST (user).** v3 committed (`b9e31d8`). If O7 keeps O2's level: collect data and train
  two generators side by side (plain L2, and classify-then-L2). Asked how much of the collection and training
  code has to change. Plan and the C2a command in §5.
- **2026-12-10 ≈ 21:00 EST (user).** Asked whether 3,000 scenes are enough and whether there is enough disk
  space. Answer in F22: yes to both (learning curves flat from about 1,350 scenes; 397 GB free). O7 finished
  meanwhile (§3).
- **2026-12-10 ≈ 21:30 EST (user).** Asked whether the switch tests depend on privileged information that the
  student cannot learn, and why not switch on "latent distance below a threshold" as at runtime. Analysis in
  F23 (a v3 fixed point found; hybrid v3.1 proposed). C2a waits for that decision.
- **2026-12-10 ≈ 21:50 EST (user).** Implement v3.1; does it also fix the grasp stalls? Done (F24); expected
  effects listed there, measured by O8 (§5).
- **2026-12-10 ≈ 22:45 EST (user).** O8 done. The project is due 2026-12-11, so collect and train now whatever the
  stalls. C2a with v3.1 (§5); Claude writes the two generators' training and deployment code during the
  collection.
