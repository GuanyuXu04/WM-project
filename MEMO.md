# MEMO: goal-conditioned policy + closed-loop subgoals (branch `keyframe-subgoals`)

This is the lab notebook for this line of work. **Update it after every run, result or decision.**
- Runbooks: `docs/GOAL_CONDITIONED_POLICY.md` (the policies), `docs/CLOSED_LOOP_SUBGOALS.md` (rule subgoals, DAgger data,
  simplified generator; written as the code lands), `docs/KEYFRAME_SUBGOAL_GENERATOR.md` (legacy generators v1/v2).
- Last updated: 2026-12-06 00:05 EST. The code for the §5 plan has landed (uncommitted) and passed the smoke tests,
  end to end. Every command is written out in §5. Nothing is running; R0 → R1 → R2 come first.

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
- **Simplified generator** (`subgoal_net.py`, `train_subgoal.py`, new; the legacy files stay). Last C latents →
  residual MLP → two 192-d residuals; loss ‖ĝ1 − g1‖² + ‖ĝ2 − g2‖² (g2 masked when absent), no weights. Best-val
  checkpoint; diagnostics: nearest-neighbour baseline, error by blocks-to-switch (the averaging suspicion), by
  novelty, train/val curves. Ablations: context 1 vs 3, width, data fraction 25 / 50 / 100%.
- **Settings.** Rules tuned on 100 train-split scenes from 220000, seed 0 (~8 min per run); val 900 only for the
  final oracle number. Collection with the deployment planner (p-goal, 16 candidates, rule g1 as the policy goal),
  train-split scenes from 230000, 2 sample seeds; target ~10k episodes (the policy's data scale), first batch
  3,000 episodes (~3.8 h) for a learning-curve check.

**As implemented (2026-12-06; details in `docs/CLOSED_LOOP_SUBGOALS.md`).**
- The rules keep no phase memory: no retry counters or latched pointers. Recovery (drop, failed grasp, collapse,
  crooked placement) comes from re-evaluating the privileged state every block. Predicates are debounced (≥ 3 of
  the last 5 control steps); forward transitions are immediate, backward ones need 2 consecutive blocks. All
  thresholds are in `rules.Bands` (the R2 tuning knobs).
- Tipped boxes count as lost and are skipped (v1). Rule events, for logging and flags only: drop, grasp_fail,
  collapse, misplaced, hand_tower, lost, stall (> 40 blocks with the same g1).
- S1 re-renders only when a spec changes: 0.6 ms per block, against 12 ms of physics per block.
- The planner for kinds `rule` / `subgoal` is `ExternalSubgoalAgent`. Config keys: `score` (`min` default, or
  `fwd`), `fwd_bonus`, `fwd_start`, `policy_goal_source` (`g1` default, or `g2`).

**Data folders and seed ranges.** All subgoal data lives under `dataset/subgoal/`.
- Tuning set: the first 100 train-split scenes from 220000 (seeds 220000–220121), sample seed 0. Its every-80
  reference goals go in `dataset/goals/scripted-train220k-100-every80/`.
- Round 0 (rule-driven), each batch a separate `--save-latents` folder, packed together into `dataset/subgoal/c0`:
  - `c0-a`: seeds 230000–231880;
  - `c0-b`: from 231881;
  - `c0-c`: from 233788.
- Round 1 (network-driven, rule-labelled): from 240000 into `dataset/subgoal/c1-a`, packed with round 0 into
  `dataset/subgoal/c01`.
- The network's validation scenes are those with `labels.gen_split == 'val'`: about 8% of scenes, so ~120 of each
  1,500.

**Experiments and status.** Order: R0 → R1 (gate) → R2-ref + R2 → R3 (ceiling gate) → C0 → T0 → E0 → round 1.
T-pre does not depend on the rules and can run at any time.

| # | experiment | size | time | status |
|---|---|---|---|---|
| R0 | grasp postures from the scripted keyframes | `scripted-train-latents`, 1,464 episodes | ~1 s | ready |
| R1 | identity test (gate) | gen-val episodes: 288 `scripted-train` + 672 `fail-allpos` | ~10 min | ready |
| R2-ref | p-goal + every-80 + goal-fwd on the tuning set | goals for 100 scenes, then 100 episodes | ~2 + ~8 min | ready |
| R2 | rule oracle tuning: `min`/g1, `fwd`, policy goal g2 | 100 episodes per variant | ~8 min each | ready |
| R3 | rule oracle, final config | val 900 | ~65–70 min | after R2 |
| T-pre | simplified net on the scripted keyframes v2 was trained on | `scripted-train-latents` | ~11 min | ready |
| C0 | DAgger round 0 collection | a 3,000 + b 3,000 + c 4,000 episodes | 3.6 + 3.6 + 4.8 h | after the R3 gate |
| T0 | G0 + ablations (context, width, data fraction) | C0 | ~2–11 min each | after C0-a |
| E0 | p-goal + G0 closed loop, with rule labels | val 900 | ~70 min | after T0 |
| C1/T1/E1 | DAgger round 1 | 3,000 episodes, retrain, val 900 | ~3.6 h + 11 min + 70 min | after E0 |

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

**Commands** (run in this order; each block can be started on its own once its inputs exist).

```bash
# R0 grasp postures: per box spec, median closed-hand finger qpos and box-in-hand offset from the scripted keyframes (~1 s; every rule run reads this file)
$PY -m assignment.training.subgoal.grasp_postures \
  --data dataset/keyframes/scripted-train-latents --out checkpoints/rules/grasp_postures.json
```
```bash
# R1 identity test (gate): rules + S1 on restored scripted states vs labels.py's next keyframe; all gen-val episodes of scripted-train (288) and fail-allpos (672), ~10 min
$PY -m assignment.training.subgoal.rules_check --out planning_eval/rules-check 2>&1 | tee planning_eval/rules-check.out
```
- Gate, on `nominal+recover`: type agreement ≥ 95%, S1 median ≤ 0.05 and p90 ≤ 0.15 gap2.
- `planning_eval/rules-check/report.txt` breaks the result down by condition, type and before / after the first
  failure. `images/` holds now | synthesized | real triptychs for a visual check.

```bash
# R2-ref (1/2) every-80 subgoal images for the 100 tuning scenes, from the scripted controller with recovery (~2 min)
$PY -m assignment.training.planning.goals --split train --start-seed 220000 --scenes 100 --every 80 \
  --out dataset/goals/scripted-train220k-100-every80
```
```bash
# R2-ref (2/2) p-goal + every-80 + goal-fwd on the tuning set: the same-scene reference for the rule variants (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind goal-fwd \
  --goals dataset/goals/scripted-train220k-100-every80/goals.npz \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name gfwd-pgoal-tune-100 2>&1 | tee planning_eval/gfwd-pgoal-tune-100.out
```
```bash
# R2a rule oracle on the tuning set: 'min' scoring, rule g1 as the policy goal (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule-tune-100-min 2>&1 | tee planning_eval/rule-tune-100-min.out
```
```bash
# R2b rule oracle on the tuning set: 'fwd' scoring (may aim at g2 when it is reachable), rule g1 as the policy goal (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true,"score":"fwd"}' \
  --run-name rule-tune-100-fwd 2>&1 | tee planning_eval/rule-tune-100-fwd.out
```
```bash
# R2c rule oracle on the tuning set: 'min' scoring, rule g2 as the policy goal (~8 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true,"policy_goal_source":"g2"}' \
  --run-name rule-tune-100-g2 2>&1 | tee planning_eval/rule-tune-100-g2.out
```
```bash
# R2 paired comparison of the rule variants against p-goal + every-80 on the same 100 tuning episodes (debugging-size CI, about ±0.27)
$PY -m assignment.training.planning.compare gfwd-pgoal-tune-100 rule-tune-100-min rule-tune-100-fwd rule-tune-100-g2
```
```bash
# R2 where first failures happen and how often each variant recovers
$PY -m assignment.training.subgoal.failure_table gfwd-pgoal-tune-100 rule-tune-100-min rule-tune-100-fwd rule-tune-100-g2
```
- Also read `Rule subgoaler events` in each `result.txt`, the `stall` events in `blocks/`, and the videos.
- Tune `rules.Bands` and repeat R2 under new run names until the rules clearly beat the reference. The rules
  set the generator's ceiling.

```bash
# R3 rule oracle on the val benchmark with the R2 winner's config (shown: R2a's; ~65–70 min): the ceiling
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule-oracle-900 2>&1 | tee planning_eval/rule-oracle-900.out
```
```bash
# R3 paired comparison against N2 (reference) and N2r
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-cond-900-repro rule-oracle-900
```
```bash
# R3 paired comparison against N2r as the reference
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900-repro rule-oracle-900
```
- Gate: collect with the rules only if R3 clearly beats both replicates (pooled ≈ 3.04).

```bash
# T-pre simplified net (plain L2, two latents) on exactly v2's training data (same dropped types and excluded condition), reported next to v2's metrics: separates the loss/architecture change from the data change (~11 min)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/keyframes/scripted-train-latents \
  --drop mid_transport mid_return --exclude shuffled_order \
  --out checkpoints/subgoal/scripted-baseline --compare checkpoints/keyframe/generator-v2/metrics.json
```
- Watch `nn_err1_med` against the model's `err1_med` and `gen_ratio` (suspicion 3, memorization), and the
  blocks-to-switch table (suspicion 4, averaging at switches).

```bash
# C0-a DAgger round 0, batch a: rule-driven p-goal (deployment planner), 1,500 train scenes from 230000 x sample seeds 0 1 = 3,000 episodes (~3.6 h, ~1.2 GB); use the R3 config
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 230000 --scenes 1500 --sample-seeds 0 1 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c0-a --run-name rule-c0-a 2>&1 | tee planning_eval/rule-c0-a.out
```
```bash
# C0 pack batch a into the flat training set (re-run with every finished batch folder listed)
$PY -m assignment.training.subgoal.pack dataset/subgoal/c0-a --out dataset/subgoal/c0
```
```bash
# C0-b batch b: the next 1,500 train scenes from 231881 x seeds 0 1 = 3,000 episodes (~3.6 h)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 231881 --scenes 1500 --sample-seeds 0 1 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c0-b --run-name rule-c0-b 2>&1 | tee planning_eval/rule-c0-b.out
```
```bash
# C0-c batch c: 2,000 train scenes from 233788 x seeds 0 1 = 4,000 episodes (~4.8 h); brings round 0 to ~10k episodes
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 233788 --scenes 2000 --sample-seeds 0 1 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c0-c --run-name rule-c0-c 2>&1 | tee planning_eval/rule-c0-c.out
```
```bash
# C0 re-pack all round-0 batches into one training set
$PY -m assignment.training.subgoal.pack dataset/subgoal/c0-a dataset/subgoal/c0-b dataset/subgoal/c0-c --out dataset/subgoal/c0
```
- An interrupted batch keeps its finished part files, and `pack` reads them even without manifest lines.

```bash
# T0 G0: simplified net on round-0 data, defaults (context 3, width 1024, depth 4; best-val checkpoint), ~11 min
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --out checkpoints/subgoal/g0
```
```bash
# T0 ablation: context 1 (current latent only) instead of 3
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --context 1 --out checkpoints/subgoal/g0-c1
```
```bash
# T0 ablation: width 512 (~4 min)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --width 512 --out checkpoints/subgoal/g0-w512
```
```bash
# T0 ablation: width 256 (~2 min)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --width 256 --out checkpoints/subgoal/g0-w256
```
```bash
# T0 ablation: 25% of the training scenes (does more data reduce the val / train gap?)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --fraction 0.25 --out checkpoints/subgoal/g0-f25
```
```bash
# T0 ablation: 50% of the training scenes
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --fraction 0.5 --out checkpoints/subgoal/g0-f50
```
```bash
# T0 train / val curves of every subgoal net
tensorboard --logdir checkpoints/subgoal
```
- Each run writes `train.log`, `metrics.json`, `curves.png` and `tb/`. Use `best.pt` in the planner.

```bash
# E0 p-goal + G0 closed loop on the val benchmark, with rule labels for the online subgoal error (~70 min); use the R3 planner config and T0's best net
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind subgoal --subgoal-net checkpoints/subgoal/g0/best.pt \
  --rule-labels --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name subgoal-g0-900 2>&1 | tee planning_eval/subgoal-g0-900.out
```
```bash
# E0 paired comparison against N2 (reference), N2r and the rule oracle
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-cond-900-repro rule-oracle-900 subgoal-g0-900
```
- `result.txt` line "Driving subgoal vs rule g1" = the on-policy subgoal error. Compare it with T0's offline val
  `err1_med`: a large gap means on-policy drift, which is what round 1 fixes.

```bash
# C1 DAgger round 1: G0 drives p-goal on new train scenes from 240000 x seeds 0 1 = 3,000 episodes, the rules label every block (~3.6 h)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind subgoal --subgoal-net checkpoints/subgoal/g0/best.pt \
  --split train --start-seed 240000 --scenes 1500 --sample-seeds 0 1 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c1-a --run-name subgoal-c1-a 2>&1 | tee planning_eval/subgoal-c1-a.out
```
```bash
# C1 aggregate round 0 and round 1 into one training set
$PY -m assignment.training.subgoal.pack dataset/subgoal/c0-a dataset/subgoal/c0-b dataset/subgoal/c0-c dataset/subgoal/c1-a --out dataset/subgoal/c01
```
```bash
# T1 G1 on the aggregated data (T0's best settings; shown: defaults)
$PY -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c01 --out checkpoints/subgoal/g1
```
```bash
# E1 p-goal + G1 closed loop on the val benchmark (~70 min)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind subgoal --subgoal-net checkpoints/subgoal/g1/best.pt \
  --rule-labels --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name subgoal-g1-900 2>&1 | tee planning_eval/subgoal-g1-900.out
```
```bash
# E1 paired comparison: G1 against G0, both p-goal replicates and the rule oracle
$PY -m assignment.training.planning.compare subgoal-g0-900 gfwd-pgoal-cond-900 gfwd-pgoal-cond-900-repro rule-oracle-900 subgoal-g1-900
```

**Reference commands** (the current best system, for pairing):
```bash
# p-goal conditioned on the every-80 subgoals, goal-fwd, full benchmark (N2 / N2r recipe)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind goal-fwd \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name gfwd-pgoal-cond-900 2>&1 | tee planning_eval/gfwd-pgoal-cond-900.out
```
```bash
# Paired comparison of a new run against both p-goal replicates (max placed; add --metric final_count / success)
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-cond-900-repro NEW_RUN
```
```bash
# Where first failures happen and how often the agent recovers (needs --block-log)
$PY -m assignment.training.subgoal.failure_table gfwd-pgoal-cond-900 NEW_RUN
```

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
