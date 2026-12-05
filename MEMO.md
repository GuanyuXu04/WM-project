# MEMO: keyframe subgoals + goal-conditioned policy (branch `keyframe-subgoals`)

This is the lab notebook for this line of work. **Update it after every run, result or decision.**
- Runbooks with the full rationale: `docs/KEYFRAME_SUBGOAL_GENERATOR.md`, `docs/GOAL_CONDITIONED_POLICY.md`.
- Last updated: 2026-12-05 10:50 EST (overnight results; full list of experiments in §2).

Conventions:
- **Dates and times** are absolute (EST).
- **Commands** are written out one by one, each with a comment saying what it does.
- **Run commands** from the repo root, after setting `PY=~/miniconda3/envs/cis6280/bin/python`.

## 0. Shared evaluation setup

- **Task.** 4 boxes, horizon 1795 steps.
- **Benchmark.** Val scenes from 100000, first 300 scenes × sample seeds 0 2 3 = **900 episodes**.
  - "-100" runs are screens on the first 100 scenes, seed 0.
- **Metric.** Mean max boxes placed. Every comparison goes through
  `python -m assignment.training.planning.compare REF RUN`, which pairs episodes by (scene, seed).
  - **Secondary metrics** (from 2026-12-05): `--metric final_count` (boxes still stacked at the end) and
    `--metric success` (all 4 stacked at the end). Max placed counts the peak, so it misses a tower knocked down
    later.
- **Fixed parts.** World model `checkpoints/stack-baseline/smwm-c3.pt`. Planner kind `keyframe`:
  `candidates 16, generate 16, execute 1`.
- **Run time.** One 900-episode run takes **~68 min** with the GPU to itself. Six back-to-back runs on 2026-12-04
  (02:08–08:58 EST) took 67–69 min each. Goal-fwd with a goal policy: 64–65 min (2026-12-05).
- **Noise floor.** EGL rendering jitter makes runs non-bit-exact. e9 against its own repro differs by +0.034 (CI ±0.09),
  so a difference below ~0.1 box is not resolvable at n = 900.
- **A 100-episode screen is one noisy draw.** p-goal on the same 100 episodes scored 3.22 in its screen and 2.99
  inside the 900-episode run (Δ −0.23 [−0.46, −0.00]). Whichever screen looks best is likely a high draw
  (finding 12).

## 1. Models and data

### Datasets
| name | content | notes |
|---|---|---|
| course BC (`dataset/derived/jepa-cache-4cube-20k` + `latents-smwm-c3`) | privileged MLP teacher (DART) rollouts, σ ≤ 0.04: 9,650 train / 1,200 val episodes | teacher ≈ 3.16 boxes mean, 50.5% full stack; the BC σ≤0.04 data itself: 2.51 placed, 38% full |
| `scripted-train(-latents)` | scripted controller, 402 scenes × 8 conditions = 3,216 episodes, 1.08 M frames | targeted interventions **only at placement 2** (first failure at 1 placed for 96–99% of them) |
| `fail-allpos(-latents)` | 1,593 scenes × 4 conditions = 6,372 episodes, 2.16 M frames, 0 errors, replay check 128/128; collected 2026-12-04 in 3.1 h, encoded by 2026-12-04 17:13 EST | `weak_grip` / `early_release` / `offset` / `miss_grasp` at `:any` placement (+recover) |

Clean policy labels (`policy_targets`), share of frames kept after masking intervened attempts and post-stop
frames:
- `scripted-train-latents`: 91%; post-failure frames 44%.
- `fail-allpos-latents`: 81%; post-failure frames 41%.

`fail-allpos` per condition:
- 4-box success: weak_grip 83%, miss_grasp 74%, early_release 48%, offset 43%.
- First-failure share by boxes placed (0/1/2/3): 15 / 26 / 30 / 29%. early_release and offset at 0 placed are only 5%,
  since a bad first placement on the bare table is rarely a failure.

**Is the injection in `scripted-train` and `fail-allpos` the same apart from the placement?** Yes for weak_grip,
early_release and offset (checked 2026-12-04 18:10 EST).
- **Code.** The source hashes stored in `scripted-train`'s manifest equal the committed `varied_boxes.py` and
  `scripted.py`. The later edits only:
  - turn the hard-coded placement 2 into `target_placement` (`:K` / `:any`);
  - add `miss_grasp`, whose random draws come after all existing ones, so the other modes' parameters are unchanged.
- **Settings.** Same: 180 s limit, no action noise, no plan variation, `+recover`, the same scene generator.
  Different scene seeds: 200000+ vs 210000+, both train split.
- **Parameters and outcomes.** Training episodes; at K = 2 the two datasets match.

  | mode, injected parameter | dataset, K | 4-box success | mean boxes |
  |---|---|---|---|
  | weak_grip, grip fraction U(0.45, 0.65) | scripted-train, 2 / fail-allpos, 2 | 86% / 84% | 3.79 / 3.76 |
  | early_release, release U(2.5, 5) cm before the goal | scripted-train, 2 / fail-allpos, 2 | 82% / 81% | 3.70 / 3.66 |
  | offset, goal moved U(3.5, 5.5) cm | scripted-train, 2 / fail-allpos, 2 | 61% / 58% | 3.37 / 3.20 |

- **What does differ.**
  - `miss_grasp` (fingers aimed 1.5–3 cm beside the box) exists only in `fail-allpos`.
  - `sweep` exists only in `scripted-train`. It is always at placement 3: the carry clearance drops 1.5–4 cm below the
    tower top, so the carried box hits the tower.
  - The *consequence* of the same injection depends on K, by mode:

    | mode | K = 1 (first box, onto the table) | K = 3–4 (onto a tower) |
    |---|---|---|
    | early_release | 94% full stack, nearly harmless | 7–9% |
    | offset | 95% | 9–13%; topples the tower, and the rebuild rarely finishes |
    | weak_grip, miss_grasp | 65–86% at every K | |

### Generators (`checkpoints/keyframe/`)
All are trained on `scripted-train-latents`, 20k steps, `failed_weight` 0.5, `--exclude shuffled_order`, seed 0.
Offline metrics are on held-out scripted scenes.

| gen | types | heads | gap2 | type acc (post-failure) | goal err med (post) | retrieval |
|---|---|---|---|---|---|---|
| v1 | 10 | 1 | 30.55 | 97.3% (96.5%) | 0.0042 (0.0057) | 97.5% |
| v2 | 8 (drop mid_transport, mid_return) | 2 | 39.6 | 97.9% (97.9%) | 0.0032 (0.0044) | 98.5% |
| v2-10t | 10 | 2 | 30.55 | 97.3% (96.6%) | 0.0041 (0.0056) | 97.5% |
| v2 on `fail-allpos` val (never trained on it) | 8 | 2 | 39.6 | 97.4% (97.6%) | 0.0032 (0.0041) | 97.8% |
| v3 (set aside) | 8, v2 recipe | 2 | | | | |

v3's planned data: `scripted-train-latents` + `fail-allpos-latents`, `--weights 2 3`. That is the ratio of the
scripted part of p-goal-fail's mix; it was `1 1` until 2026-12-04 22:00 EST (§7). Set aside 2026-12-04 22:55 EST,
since v2 already covers `fail-allpos` (finding 8).

### Policies
| policy | path | data | goal |
|---|---|---|---|
| course ("base") | `checkpoints/stack-baseline/df-smwm-c1-sigma04.pt` | course BC σ ≤ 0.04 | none |
| p-goal | `checkpoints/policy/p-goal/policy.pt` | course BC, original recipe | hindsight Δ ~ U{1..24} blocks, dropout 0.3 |
| p-goal-fail | `checkpoints/policy/p-goal-fail/policy.pt` | BC 0.5 + scripted-train 0.2 + fail-allpos 0.3, clean labels, intervened attempts masked | same |
| p-goal-fail-clean | `checkpoints/policy/p-goal-fail-clean/policy.pt` | as p-goal-fail, but `scripted-train` without `early_release+`, `offset+`, `weak_grip+`, `sweep` (keeps 1,608 of 3,216 episodes) | same |

**p-goal vs p-goal-fail: only the training data differs.**
- **Same.** Model (39.6 M parameters; dim 512, depth 8, context 1, horizon 16), recipe (batch 1024, lr 3e-4, 200k
  steps, EMA 0.999, seed 0), goal definition and dropout, normalization stats (from the course checkpoint), and
  how evaluation uses them.
- **Batch mix.**

  | source | p-goal | p-goal-fail | train anchors | labels |
  |---|---|---|---|---|
  | course BC (teacher, σ ≤ 0.04) | 100% | 50% | 3.24 M | executed actions (original recipe) |
  | `scripted-train-latents` (8 conditions, failures only at placement 2) | | 20% | 0.89 M | controller's clean actions, intervened attempts masked |
  | `fail-allpos-latents` (4 failure modes at any placement) | | 30% | 1.57 M | same |

  So ~21% of each p-goal-fail batch is post-failure recovery by the scripted controller.
- **Validation.** Scripted sources are validated on held-out generator-split scenes. They get extra curves for
  post-failure frames (`mse_all_*_kf*_post`).
- **Caveats.**
  - p-goal-fail sees half as much BC data, so its `loss_bc` may end slightly above p-goal's 0.2356. That is expected.
    In the 2×2, "failure data" therefore means: add the scripted data *and* halve the BC exposure.
  - Two experts with different styles (teacher, scripted controller) are mixed in one context-1 policy. The hindsight
    goal comes from the same expert's trajectory, so it partly tells them apart.
- **Where the failures in the mix happen** (checked 2026-12-04 17:55 EST).
  - Why `scripted-train` is in the mix: it holds conditions `fail-allpos` lacks (nominal, iid noise, vary,
    shuffled_order, sweep). Its weight 0.2 vs 0.3 roughly follows data size (0.89 M vs 1.57 M train frames).
  - Side effect: its three targeted conditions fail at 1 box placed (the old hard-coded placement 2), and `sweep` at 2.
    That overweights failures at 1 placed.
  - Post-failure labelled frames in the scripted part of a batch, by boxes placed at the first failure:

    | | 0 | 1 | 2 | 3 |
    |---|---|---|---|---|
    | `scripted-train` share | 6% | 25% | 8% | 1% |
    | `fail-allpos` share | 16% | 21% | 16% | 7% |
    | **combined** | **22%** | **46%** | **24%** | **8%** |
    | course policy, first failure (episodes): `kf-v2-min-900` | 26% | 38% | 26% | 9% |
    | course policy, first failure (episodes): `e9` | 18% | 38% | 36% | 8% |

  - So the mix is close to where the deployed policy really fails. It overweights 1 placed moderately (46% vs 38%).
    Recommendation (2026-12-04): keep the running p-goal-fail; the user has not decided yet.

## 2. Results

### Every experiment on this branch (2026-12-03 → 2026-12-05)
The branch starts 2026-12-03; its first commit is `83e8258` (2026-12-04 02:11 EST). The earlier e-series
(e5–e12, 2026-11-26 → 11-28) ran on other branches; only e9 is used here, as the reference.

**Data, models and offline checks**

| # | when (EST) | experiment | result |
|---|---|---|---|
| D1 | 2026-12-03 ≈ 20:10 | `pilot`: 49 scripted episodes, 8 scenes | pipeline and label check; not used for training |
| D2 | 2026-12-03 → 21:26, encoded 22:01 | `scripted-train`: 402 scenes × 8 conditions = 3,216 episodes | 1.08 M block frames, 141.7 k keyframes; targeted failures only at placement 2, `sweep` at 3 (§1) |
| D3 | 2026-12-03 22:57 | `scripted-val`: 111 nominal episodes, val split, encoded | collected; the folder is no longer in `dataset/keyframes` |
| M1 | 2026-12-03 22:41 | generator v1 (10 types, 1 head) | type acc 97.3%, goal err median 0.0042, retrieval 97.5% |
| M2 | 2026-12-04 00:07 | latent readout (`checkpoints/keyframe/readout`) | hand 0.33 cm median (p90 0.88), fingers 0.006 rad, held 98.9%, touch 97.7%, box 0.29 cm |
| M3 | 2026-12-04, before 00:35 | generator v2 (8 types, 2 heads) | type acc 97.9%, goal err 0.0032, retrieval 98.5% |
| M4 | 2026-12-04 01:13 | generator v2-10t (10 types, 2 heads) | type acc 97.3%, goal err 0.0041, retrieval 97.5% |
| M5 | 2026-12-04 10:33 → 16:59 | policy p-goal (course BC, hindsight goals) | val loss 0.2356; goal vs null token −17% (first block) |
| D4 | 2026-12-04 → 14:02 (3.1 h), encoded 17:13 | `fail-allpos`: 1,593 scenes × 4 modes at any placement = 6,372 episodes | 2.16 M frames, 0 errors; 4-box success 43–83% by mode (§1) |
| M6 | 2026-12-04 17:17 → 22:51 | policy p-goal-fail (BC 0.5 + `scripted-train` 0.2 + `fail-allpos` 0.3) | val `loss_bc` 0.2386; goal vs null −24% on post-failure frames |
| O1 | 2026-12-04 22:53 | H2 offline check: v2 on `fail-allpos` val | post-failure type acc 0.976 vs 0.979 on its own val: H2 refuted (finding 8) |
| G1 | 2026-12-05 00:35 | goal files every-160 and stages, derived from every-80 | made, not used (spacing sweep dropped) |
| M7 | 2026-12-05 01:02 → 06:37 | policy p-goal-fail-clean (p-goal-fail minus 4 placement-specific conditions) | val `loss_bc` 0.2381; goal vs null −24% on `fail-allpos` post-failure frames |

**Closed-loop evaluations.** "100" = first 100 val scenes, seed 0; "900" = 300 scenes × seeds 0 2 3.
- Max = mean max boxes placed (the main metric); final = boxes still stacked at the end; success = 4 stacked at
  the end.
- Δ is paired against the reference named. The verdict needs the CI to exclude 0.
- Run names are under `planning_eval/`. Planner settings: `candidates 16, generate 16, execute 1` unless noted.

| # | run | when (EST) | policy | subgoals, scoring | n | max | final | success | Δ max [95% CI] | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | `e9-goal-fwd-c16-300` | 2026-11-26 | course | every-80, goal-fwd + holding probe | 900 | 1.910 | 1.536 | 7.3% | ref | |
| ref | `e9-goal-fwd-c16-300-repro` | 2026-11-26 | course | same | 900 | 1.944 | 1.540 | 6.7% | vs e9 +0.034 [−0.05, +0.12] | tie |
| K1 | `kf-v1` (= `kf-v1-min-100`) | 2026-12-03 23:13 / 23:36 | course | v1, `min` | 100 | 1.70 | 1.26–1.28 | 4–7% | vs e9 −0.32 [−0.6, −0.0] | worse |
| K2 | `kf-v1-diag` | 2026-12-03 22:53 | course | v1, `min` | 2 | | | | block logs and videos only | |
| K3 | `kf-v2-min-100` | 2026-12-04 00:35 | course | v2, `min` | 100 | 1.87 | 1.56 | 8% | vs e9 −0.15 [−0.45, +0.15] | tie |
| K4 | `kf-v2-fwd-100` | 2026-12-04 00:44 | course | v2, `fwd` | 100 | 1.83 | 1.46 | 8% | vs e9 −0.19 [−0.48, +0.10] | tie |
| K5 | `kf-v2-fwd-hold-100` | 2026-12-04 00:53 | course | v2, `fwd` + `hold_weight` 1 | 100 | 1.62 | 1.19 | 2% | vs e9 −0.40 [−0.67, −0.13] | worse |
| K6 | `kf-v2-10t-min-100` | 2026-12-04 01:22 | course | v2-10t, `min` | 100 | 1.94 | 1.54 | 8% | vs e9 −0.08 [−0.40, +0.24] | tie |
| K7 | `kf-v2-10t-fwd-100` | 2026-12-04 01:30 | course | v2-10t, `fwd` | 100 | 1.93 | 1.56 | 5% | vs e9 −0.09 [−0.38, +0.20] | tie |
| K8 | `diag-kf-v2-10t-min-64` | 2026-12-04 01:45 | course | v2-10t, `min` | 64 | 1.89 | 1.39 | 2% | block logs for analysis | |
| K9 | `kf-v2-10t-min-900` | 2026-12-04 03:16 | course | v2-10t, `min` | 900 | 1.934 | 1.434 | 7.0% | vs e9 +0.024 [−0.08, +0.12] | tie |
| K10 | `kf-v2-10t-fwd-900` | 2026-12-04 04:24 | course | v2-10t, `fwd` | 900 | 1.903 | 1.506 | 7.0% | vs e9 −0.007 [−0.11, +0.09] | tie |
| K11 | `kf-v2-min-900` | 2026-12-04 05:33 | course | v2, `min` | 900 | 1.956 | 1.540 | 8.0% | vs e9 +0.046 [−0.05, +0.14] | tie |
| K12 | `kf-v2-fwd-900` | 2026-12-04 06:40 | course | v2, `fwd` | 900 | 1.892 | 1.430 | 6.9% | vs e9 −0.018 [−0.12, +0.08] | tie |
| K13 | `kf-v1-min-900` | 2026-12-04 07:49 | course | v1, `min` | 900 | 1.878 | 1.449 | 8.4% | vs e9 −0.032 [−0.13, +0.07] | tie |
| K14 | `kf-v2-fwd-hold-900` | 2026-12-04 08:58 | course | v2, `fwd` + `hold_weight` 1 | 900 | 1.793 | 1.328 | 3.6% | vs e9 −0.117 [−0.21, −0.02] | **worse** |
| S1 | `gfwd-pgoal-fail-cond-100` | 2026-12-04 23:09 | p-goal-fail | every-80, goal-fwd | 100 | 3.03 | 2.51 | 34% | vs e9 +1.01 [+0.70, +1.32] | **better** |
| S4 | `gfwd-pgoal-cond-100` | 2026-12-04 23:17 | p-goal | every-80, goal-fwd | 100 | 3.22 | 2.57 | 39% | vs e9 +1.20 [+0.89, +1.51] | **better** (a high draw, see N2) |
| S12 | `kf-v2-min-pgoal-100` | 2026-12-04 23:35 | p-goal | v2, `min` | 100 | 1.96 | 1.26 | 3% | vs K11 +0.03 [−0.29, +0.35]; vs S4 −1.26 | tie; vs S4 worse |
| S3 | `kf-v2-min-pgoal-fail-100` | 2026-12-04 23:44 | p-goal-fail | v2, `min` | 100 | 1.85 | 1.18 | 5% | vs K11 −0.08 [−0.39, +0.23]; vs S1 −1.18 | tie; vs S1 worse |
| S6 | `gfwd-base-100` | 2026-12-04 23:52 | course | every-80, goal-fwd (current code) | 100 | 1.99 | 1.59 | 10% | vs e9 −0.03 [−0.29, +0.23] | tie (code OK) |
| S10 | `gfwd-pgoal-fail-uncond-100` | 2026-12-05 00:00 | p-goal-fail, null goal | every-80, goal-fwd | 100 | 1.91 | 1.46 | 7% | vs e9 −0.11 [−0.42, +0.20] | tie |
| N5 | `kf-v2-min-pgoal-fail-clean-100` | 2026-12-05 06:45 | p-goal-fail-clean | v2, `min` | 100 | 1.75 | 1.40 | 3% | vs K11 −0.18 [−0.47, +0.11] | tie |
| N4 | `gfwd-pgoal-fail-clean-cond-900` | 2026-12-05 07:49 | p-goal-fail-clean | every-80, goal-fwd | 900 | 2.950 | 2.352 | 29.9% | vs N2 −0.062 [−0.15, +0.02] | tie |
| N1 | `gfwd-pgoal-cond-c1-100` | 2026-12-05 07:53 | p-goal | every-80, goal-fwd, **1 candidate** | 100 | 2.68 | 2.08 | 23% | vs N2 on these episodes −0.31 [−0.57, −0.05]; vs e9 +0.66 [+0.35, +0.97] | worse; better |
| N2 | `gfwd-pgoal-cond-900` | 2026-12-05 08:57 | p-goal | every-80, goal-fwd | 900 | **3.012** | **2.354** | **32.2%** | vs e9 +1.102 [+1.01, +1.20] | **better (best so far)** |
| N3 | `gfwd-pgoal-fail-cond-900` | 2026-12-05 10:03 | p-goal-fail | every-80, goal-fwd | 900 | 2.888 | 2.128 | 23.4% | vs N2 −0.124 [−0.21, −0.04] | **worse** |

**Offline analyses of these runs**, in §3:
- stuck phase after the last placement (finding 2);
- world-model optimism about grasps (finding 3);
- `unfamiliar_input` and `analyze_blocks` (findings 4, 10);
- `failure_table` recovery (findings 5, 10, 11);
- drop locations by box size (finding 6).

### 900-episode runs, goal policies (overnight 2026-12-05)
- Every-80 subgoals, goal-fwd, `"policy_goal": true`. Paired on the same 900 episodes.
- Events are per episode.

| run | policy | max | final | success | max ≥ 4 | grasp failures | collapses | ground falls | episodes with no failure |
|---|---|---|---|---|---|---|---|---|---|
| N2 | p-goal | **3.012** | **2.354** | **32.2%** | 40.6% | 0.69 | 0.36 | 0.067 | 29% |
| N3 | p-goal-fail | 2.888 | 2.128 | 23.4% | 31.6% | 0.86 | 0.46 | 0.127 | 21% |
| N4 | p-goal-fail-clean | 2.950 | 2.352 | 29.9% | 37.3% | 0.69 | 0.29 | 0.042 | 26% |

| paired Δ [95% CI] | max | final | success |
|---|---|---|---|
| p-goal-fail − p-goal | **−0.124 [−0.21, −0.04]**, p = 0.003 | **−0.227 [−0.34, −0.11]**, p < 0.001 | **−8.8 pp [−12.7, −4.9]**, p < 0.001 |
| clean − p-goal | −0.062 [−0.15, +0.02], p = 0.17 | −0.002 [−0.12, +0.11], p = 0.98 | −2.3 pp [−6.3, +1.7], p = 0.25 |
| clean − p-goal-fail | +0.062 [−0.02, +0.15], p = 0.16 | **+0.224 [+0.11, +0.34]**, p < 0.001 | **+6.4 pp [+2.6, +10.3]**, p = 0.002 |
| each vs e9 | p-goal +1.10, p-goal-fail +0.98, clean +1.04 (all CI ±0.10) | | |

The same systems on the 100 screened episodes (first 100 scenes, seed 0):

| | e9 | p-goal | p-goal-fail | p-goal-fail-clean | p-goal, 1 candidate |
|---|---|---|---|---|---|
| screen run (S4, S1, N1) | | 3.22 | 3.03 | | 2.68 |
| inside the 900-episode run | 2.02 | 2.99 | 2.97 | 2.83 | |

### 900-episode runs (300 scenes × seeds 0 2 3), course policy
Δ is paired against e9 on the same 900 episodes.

| run | date | planner / generator / score | mean ± SE | Δ vs e9 [95% CI] | p | verdict |
|---|---|---|---|---|---|---|
| `e9-goal-fwd-c16-300` | 2026-11-26 | goal-fwd, fixed every-80 subgoals, holding probe | **1.910 ± 0.037** | ref | | |
| `e9-goal-fwd-c16-300-repro` | 2026-11-26 | same | 1.944 ± 0.037 | +0.034 [−0.05, +0.12] | 0.42 | tie (noise floor) |
| `kf-v2-min-900` | 2026-12-04 | keyframe v2, `min` | **1.956 ± 0.037** | +0.046 [−0.05, +0.14] | 0.37 | tie |
| `kf-v2-10t-min-900` | 2026-12-04 | keyframe v2-10t, `min` | 1.934 ± 0.037 | +0.024 [−0.08, +0.12] | 0.65 | tie |
| `kf-v2-10t-fwd-900` | 2026-12-04 | keyframe v2-10t, `fwd` | 1.903 ± 0.036 | −0.007 [−0.11, +0.09] | 0.92 | tie |
| `kf-v2-fwd-900` | 2026-12-04 | keyframe v2, `fwd` | 1.892 ± 0.036 | −0.018 [−0.12, +0.08] | 0.74 | tie |
| `kf-v1-min-900` | 2026-12-04 | keyframe v1, `min` | 1.878 ± 0.038 | −0.032 [−0.13, +0.07] | 0.54 | tie |
| `kf-v2-fwd-hold-900` | 2026-12-04 | keyframe v2, `fwd` + `hold_weight` 1.0 | 1.793 ± 0.033 | −0.117 [−0.21, −0.02] | 0.018 | **worse** |

### 100-scene screens (seed 0), course policy, 2026-12-03 to 2026-12-04
Δ is paired against e9 on the same 100 episodes.

| run | mean | Δ vs e9 [95% CI] |
|---|---|---|
| course baseline (fixed every-80, endpoint score) | 1.34 | |
| `kf-v1`, `kf-v1-min-100` | 1.70 | −0.32 [−0.6, −0.0], worse |
| `kf-v2-min-100` | 1.87 | −0.15 [−0.45, +0.15] |
| `kf-v2-fwd-100` | 1.83 | −0.19 [−0.48, +0.10] |
| `kf-v2-fwd-hold-100` | 1.62 | −0.40 [−0.67, −0.13], worse |
| `kf-v2-10t-min-100` | 1.94 | −0.08 [−0.40, +0.24] |
| `kf-v2-10t-fwd-100` | 1.93 | −0.09 [−0.38, +0.20] |
| `diag-kf-v2-10t-min-64` (64 scenes, block log for analysis) | 1.89 | |

### 100-scene screens (seed 0), goal policies, 2026-12-04 23:00 → 2026-12-05 00:20 EST
- Δ is paired on the same 100 episodes. e9 on these episodes: 2.02; `kf-v2-min-900` on them: 1.93.
- Teacher ≈ 3.16 mean, 50.5% full stack.
- Every-80 rows use goal-fwd; v2 rows use keyframe v2 with `min` scoring. "cond" = `"policy_goal": true`.

| # | run | subgoals | policy | mean ± SE | ≥2 / ≥3 / 4 | paired Δ [95% CI] | verdict |
|---|---|---|---|---|---|---|---|
| S6 | `gfwd-base-100` | every-80 | course | 1.99 ± 0.12 | 66 / 32 / 12% | vs e9: −0.03 [−0.29, +0.23] | tie (port OK) |
| S4 | `gfwd-pgoal-cond-100` | every-80 | p-goal | **3.22 ± 0.09** | 97 / 77 / 49% | vs e9: +1.20 [+0.89, +1.51] | **better** |
| S1 | `gfwd-pgoal-fail-cond-100` | every-80 | p-goal-fail | 3.03 ± 0.11 | 90 / 75 / 41% | vs e9: +1.01 [+0.70, +1.32]; vs S4: −0.19 [−0.45, +0.07] | **better**; vs S4 tie |
| S10 | `gfwd-pgoal-fail-uncond-100` | every-80 | p-goal-fail, null goal | 1.91 ± 0.11 | 62 / 30 / 8% | vs e9: −0.11 [−0.42, +0.20] | tie |
| S12 | `kf-v2-min-pgoal-100` | v2 | p-goal | 1.96 ± 0.11 | 61 / 32 / 10% | vs `kf-v2-min-900`: +0.03 [−0.29, +0.35]; vs S4: −1.26 [−1.54, −0.98] | tie; vs S4 **worse** |
| S3 | `kf-v2-min-pgoal-fail-100` | v2 | p-goal-fail | 1.85 ± 0.10 | 57 / 27 / 7% | vs `kf-v2-min-900`: −0.08 [−0.39, +0.23]; vs S1: −1.18 [−1.50, −0.86] | tie; vs S1 **worse** |

S4 and S1 were high draws. On the same episodes inside the 900-episode runs, p-goal gets 2.99 and p-goal-fail 2.97
(finding 12).

### Policy training
**p-goal** (2026-12-04 10:33 → 16:59 EST, 6h02m; partly sharing the GPU with `render_encode`). Final, step 200k:
- Train loss 0.2326, val loss 0.2356: no overfitting. Val loss flattened from ~150k.
- The goal is informative. Sampled action MSE on val, goal vs null token:
  - first block: 0.1470 vs 0.1780 (−17%);
  - all 16 blocks: 0.2346 vs 0.2731 (−14%).

**p-goal-fail** (2026-12-04 17:17 → 22:51 EST, 5h34m, GPU alone). Final, step 200k (EMA):
- Val loss flat from ~150k (0.1117 → 0.1114).
- Val `loss_bc` 0.2386, vs p-goal's 0.2356. This is the expected small cost of half the BC exposure.
- Per-source train vs val in TensorBoard: not checked yet.
- The goal is informative, sampled action MSE goal vs null token:

  | val frames | first block | all 16 blocks |
  |---|---|---|
  | BC | 0.147 vs 0.184 (−20%) | 0.246 vs 0.284 (−13%) |
  | `scripted-train`, post-failure | | 0.251 vs 0.312 (−19%) |
  | `fail-allpos`, post-failure | | 0.149 vs 0.195 (−24%) |

  So the goal helps at least as much after failures as on BC.
- p-goal on BC: 0.147 / 0.235 (conditioned). p-goal-fail matches it on the first block and is +0.011 on all blocks.

**p-goal-fail-clean** (2026-12-05 01:02 → 06:37 EST, 5h34m, GPU alone). Final, step 200k (EMA):
- The filter worked as intended. `scripted-train` kept 1,608 and excluded 1,608 episodes (0.47 M train anchors);
  `fail-allpos` kept all 6,372. The batch split was 50 / 20 / 30%.
- Val `loss_bc` 0.2381: the same as p-goal-fail (0.2386), as expected with the same BC share.
- Goal use, sampled action MSE goal vs null token:

  | val frames | first block | all 16 blocks |
  |---|---|---|
  | BC | 0.146 vs 0.184 (−21%) | 0.246 vs 0.285 (−14%) |
  | `fail-allpos`, post-failure | | 0.159 vs 0.208 (−24%) |

  - The relative gain matches p-goal-fail (−24%); the absolute error is ~6% higher (0.159 vs 0.149).
  - `kf0` (`scripted-train`) is not comparable with p-goal-fail: its val set lost the excluded conditions.

## 3. Findings so far

1. **Plateau at ~1.9.** Every planner on the course policy is tied with e9; only `fwd-hold` is worse. Generated
   subgoals (v1/v2/v2-10t, `min`/`fwd`) are no better than the fixed every-80 subgoals. Within the keyframe runs:
   - `min` ≥ `fwd`;
   - 8 types ≈ 10 types;
   - v1 (1 head) ≈ v2.
2. **The loss sits after the first failure.**
   - 55–60% of every unfinished episode comes after its last placement.
   - In that stuck phase an episode makes ~2 grasp attempts; ~1.1 fail, and of the ~0.6 lifts almost all are
     dropped. This holds for both e9 and kf.
3. **The world model is optimistic about grasps after failures.** Take blocks where the generator asks for "grasped,
   about to lift" and the world model says a candidate gets there. The box is really held within 5 s:
   - 86% of the time before any failure;
   - 33% in the stuck phase.
4. **Generator inputs are off-distribution on the policy's states (H1).**
   - `unfamiliar_input` fires on ~15% of blocks before a failure and ~40% after (1% expected), although offline
     type accuracy is 98%.
   - `analyze_blocks` on `kf-v2-min-900`: a physically wrong subgoal on 25% of blocks before the first failure and
     49% after; 94% of episodes are stuck ≥ 10 blocks on a wrong subgoal somewhere.
5. **Recovery by placement (`failure_table`, block logs, `kf-v2-min-900`).** "Placed again" is the share of episodes
   whose tower later gets higher than at the first failure.

   | boxes placed at 1st failure | episodes | placed again | height gained |
   |---|---|---|---|
   | 0 | 179 | 61% | +0.83 |
   | 1 (the placement v2 saw failures at) | 266 | 18% | +0.15 |
   | 2 | 181 | 23% | +0.08 |
   | 3 | 59 | 24% | +0.12 |
   | no failure | 209 | max placed 2.71 | |

   - No advantage at the trained placement. So **with the course policy**, the generator's failure coverage (H2) is
     not the bottleneck: the policy cannot execute recovery, and H1 hides any coverage effect.
   - The offline check in finding 8 shows v2 already covers those scripted post-failure states. So a v3 × p-goal-fail
     interaction is no longer expected.
6. **Drops are mid-carry slips, by size, not material.**
   - 81–85% of drops happen in transit, a median 112–190 steps after the lift.
   - Drop/lift by box: 55 mm boxes 0.14–0.21; 85 mm 0.40–0.55; 85 mm onto a tower 0.37–0.73.
   - Box material has no consistent effect.
   - Failure data does not fix the missing grip sensing; it can only teach recovery.
7. **The teacher behind the BC data was never trained on targeted failures.**
   - It was trained on nominal+recover, iid noise+recover and DART noise+recover.
   - So `fail-allpos` adds new states and labels.
   - The scripted controller (96% full stack) is a stronger expert than the teacher (~3.2 boxes).
8. **H2 is refuted offline: v2 already generalizes to failures at every placement** (2026-12-04 22:53 EST, `checkpoints/keyframe/generator-v2/eval-fail-allpos`).
   v2 never saw `fail-allpos`. On its held-out scenes, v2 does as well as on its own val scenes:

   | metric | v2, own val (scripted-train) | v2, `fail-allpos` val |
   |---|---|---|
   | type acc | 0.979 | 0.974 |
   | type acc, post-failure | 0.979 | **0.976** |
   | goal error median (post-failure) | 0.0032 (0.0044) | 0.0032 (0.0041) |
   | goal error p90 | 0.0285 | 0.0495 |
   | reached (< 0.25) | 96.3% | 95.8% |
   | retrieval | 98.5% | 97.8% |
   | type2 acc | 97.1% | 96.2% |
   | `pre_release` acc (worst type) | 94.2% | 90.5% |

   - Medians are unchanged. Only the tail (p90) and `pre_release` get worse; p90 is still far below the reach
     threshold 0.25.
   - Placements 2–3 hold ~60% of the post-failure frames. So no placement group can hide a large drop: if all of the
     0.003 drop sat in a group with a quarter of the frames, that group would still be at ≈ 0.967.
   - Likely reason: what comes after a failure (pre_return → back to the box → pre_descend) looks the same at every
     placement. `scripted-train`'s iid-noise + recover episodes also fail naturally at all placements.
   - Together with finding 5 (online, no advantage at the trained placement), **failure coverage is not the
     generator's problem**. The remaining problem is H1: the policy's own states (finding 4). More scripted data
     (v3) cannot fix that. What could: keyframe labels on the policy's or the teacher's states (DAgger relabel, §7).
9. **Goal policies + the provided every-80 subgoals jump from 2.0 to 3.0–3.2 boxes. No train/test leakage was found**
   (checked 2026-12-04 23:25 EST, after S1 and S4). At 900 episodes the jump is 1.91 → 2.89–3.01 (finding 12).
   - **Scenes don't overlap.**
     - BC cache: 400000–419999.
     - `scripted-train`: 200000–200498. `fail-allpos`: 210000–211999.
     - Eval: 100035–103240. None of those 300 scenes is in any training set.
     - The goals file covers exactly the 300 eval scenes. Only the planner reads it, at test time.
   - **The eval code and env are unchanged where it matters** (diff vs `83e8258`, the clean commit of
     `kf-v2-min-900`).
     - `evaluate.py`, `vec.py` and `agent.py` only add the goal-fwd kind and the `policy_goal` plumbing.
     - The edits to `varied_boxes.py` touch only the scripted controller's failure injection, not the evaluation
       env.
     - S6 (`gfwd-base-100`, course policy, current code) checks this empirically. It should tie with e9 (2.02).
   - **The policy sees only the active subgoal.**
     - `_policy_goal` z-scores `self.goal = self.goals[goal_index(z)]`, the current every-80 frame from `goals.npz`.
     - No privileged state, nothing from the agent's own future.
   - **Where the gain comes from.**
     - The every-80 images are frames of a scripted reference run of the same scene (`assignment/planning/README.md`).
       The scripted controller stacks all 4 boxes 96% of the time.
     - A goal policy is told every 8 s what the scene should look like next: the hand position, which box goes
       where. So it can follow that run directly. The course policy could only be *selected* toward it among 16
       samples.
     - First evidence: with generator subgoals instead (S12, no reference run), p-goal is at 2.00 after 16/100
       episodes, no jump.
     - A 3.16-box executor following a ~3.9-box plan reaching ≈ 3.2 is plausible.
   - **So the gain is the official test-time input used well, not leakage.**
     - e9 and every earlier planner already used the same subgoal images, for scoring. So S1/S4 vs e9 holds the
       information fixed; only how it is used changes (user's point, 2026-12-04 23:35 EST).
     - The only way to avoid these images altogether is generator subgoals (S3, S12). The course does not forbid
       using them.
   - **p-goal (BC only) vs p-goal-fail:** 3.22 vs 3.03 (−0.19, not resolved at n = 100). The failure data does not
     help here, although the reference runs come from the scripted controller whose data p-goal-fail saw.
     - Resolved at 900 episodes: −0.124 [−0.21, −0.04]. The cause is `scripted-train`'s placement-specific
       conditions (finding 11).
   - **Controls, done 2026-12-05 00:20 EST:**
     - S6 (course policy, current code) ties e9 (−0.03): the code and env don't inflate scores.
     - S10 (same p-goal-fail network, null goal) is back at baseline (1.91, −0.11 vs e9). So the gain comes from the
       goal input, not from retraining.
10. **Generator subgoals erase the goal policies' gain** (S12, S3; analysis 2026-12-05 00:30 EST).
    - **The numbers.** With v2's subgoals, p-goal gets 1.96 and p-goal-fail 1.85, a tie with the course policy on
      the same generator (`kf-v2-min-900`: 1.93 on these episodes). Against the same policy on every-80 frames that
      is −1.26 and −1.18.
    - **Correction (2026-12-05).** The generator never helped the course policy. `kf-v2-min-900` vs e9 is +0.046
      [−0.05, +0.14], a tie. As a *scoring target* it was as good as the every-80 frames; as a *policy input* it is
      far worse.
    - **Why the asymmetry is expected.**
      - Scoring picks among 16 samples from a goal-agnostic prior, so a wrong subgoal can only mis-rank reasonable
        proposals.
      - A goal policy pursues whatever it is given, so a wrong subgoal gets executed.
    - **v2's subgoals are wrong often on the deployed policy's states**, as often as with the course policy:

      | `analyze_blocks`, share of blocks | before the 1st failure | after it |
      |---|---|---|
      | any physically wrong subgoal: course policy (`kf-v2-min-900`) | 25% | 49% |
      | same: p-goal (S12) | 23% | 48% |
      | same: p-goal-fail (S3) | 21% | 43% |
      | `goal_off_box`: grasp-type subgoal whose hand is > 3 cm from every free box (S12) | 18% | 43% |

      - 96% of S12's episodes are stuck ≥ 10 blocks on a wrong subgoal somewhere.
      - p-goal-fail's states look a bit more like the generator's training states (`unfamiliar_input` 0.16, vs
        0.20 for p-goal and 0.24 for the course policy). That does not lift its score.
    - **Recovery** (`failure_table`): share of episodes that place again after a first failure at 0 / 1 boxes
      placed.

      | run | after a failure at 0 placed | after a failure at 1 placed | episodes with a failure |
      |---|---|---|---|
      | p-goal + every-80 (S4) | 83% | 78% | 64% |
      | p-goal + every-80 (N2, 900 episodes; S4 was a high draw) | 78% | 52% | 71% |
      | p-goal + v2 (S12) | 56% | 27% | 85% |
      | course + v2 (`kf-v2-min-900`) | 61% | 18% | 77% |

      With correct goals the goal policy also recovers; with v2's goals it doesn't.
    - **The clean policy doesn't change this** (N5, 2026-12-05). p-goal-fail-clean + v2: 1.75, −0.18
      [−0.47, +0.11] vs `kf-v2-min-900`, a tie. Its subgoals are wrong as often: 22% of blocks before the first
      failure, 46% after (`goal_off_box` 16% / 40%). The three goal policies with v2 (1.96 / 1.85 / 1.75) are not
      resolved from each other. The generator path is limited by H1, whatever the policy's failure data.
    - **Open question U1.** Would *accurate* keyframe-type goals work as policy inputs?
      - Spacing: every-80 frames are 16 blocks apart. Keyframes are ~9 blocks apart (8 per ~360-step placement).
        Stages are ~72 blocks apart. The policy was trained on Δ ∈ 1..24 blocks.
      - A reference-keyframe test would answer it (§7, an idea, not scheduled).
11. **The placement-specific failure data hurt p-goal-fail. Without it, the policy is back at p-goal's level**
    (overnight queue, analysis 2026-12-05 10:40 EST; tables in §2).
    - **Against p-goal**, paired on 900 episodes:
      - p-goal-fail is worse on all three metrics: max −0.12, final −0.23, success −8.8 pp.
      - p-goal-fail-clean ties on all three: −0.06, −0.00, −2.3 pp.
    - **Clean against p-goal-fail:** final +0.22 [+0.11, +0.34] and success +6.4 pp, both resolved. Max is +0.06,
      not resolved.
    - **The deficit sits where the removed conditions were injected.**
      - `scripted-train`'s targeted conditions fail at 1 box placed (§1). Episodes whose first failure comes at
        1 placed:

        | | p-goal | p-goal-fail | clean |
        |---|---|---|---|
        | first failure at 1 box placed | 101 | **166** | 103 |
        | of these, a grasp failure | 32 | **60** | 24 |

      - Collapses per episode: 0.36 / **0.46** / 0.29. Ground falls: 0.067 / **0.127** / 0.042.
      - `sweep` makes the carried box hit the tower, and offset topples it (§1). Both fit the extra collapses.
        Collapses come after the peak, which is why final and success show the effect more clearly than max.
    - **Caveats.**
      - Only max placed was chosen as the metric in advance. On max, clean lies between p-goal and p-goal-fail and
        is resolved from neither.
      - Final and success were read after the data was in. Their p ≤ 0.002 and the matching location make chance
        unlikely, but count them as one finding, not three.
      - It is unknown how masked labels still teach the failure. Two possibilities: hindsight goals that point at
        post-failure states, and unmasked frames next to the intervention. Neither has been tested.
    - **The clean failure data does not help either, with every-80 subgoals.** Clean vs p-goal is −0.06 / −0.00 /
      −2.3 pp, all ties within ~±0.1 box.

      Recovery after a first failure is also similar (`failure_table`, share that places again):

      | boxes placed at the first failure | p-goal | p-goal-fail | clean |
      |---|---|---|---|
      | 0 | 78% | 60% | 78% |
      | 1 | 52% | 66% | 50% |
      | 2 | 36% | 35% | 31% |
      | 3 | 18% | 13% | 24% |

      A possible reason: the every-80 subgoals follow the reference run's clock, not the episode's state, so they
      cannot point the policy at a dropped box. That is not tested.
12. **The 100-episode screens overstated the goal policies. On the full benchmark p-goal reaches 3.01**
    (2026-12-05).
    - **Each run is a fresh draw**, through policy sampling and EGL jitter.
      - p-goal, same 100 episodes: 3.22 in S4, 2.99 inside N2. That is Δ −0.23 [−0.46, −0.00], p = 0.058.
      - p-goal-fail: 3.03 in S1, 2.97 inside N3.
      - S4 was a high draw, so a screen picked for looking best is biased upward.
    - **900 episodes vs e9 (1.910):**
      - p-goal +1.10 [+1.01, +1.20];
      - p-goal-fail +0.98;
      - p-goal-fail-clean +1.04.

      The jump is real. Quote it as ≈ +1.1 boxes, not +1.2.
    - **Best system so far:** p-goal + every-80 subgoals + goal-fwd, 16 candidates (N2). It scores 3.012 max,
      2.354 final and 32.2% success. That is near the teacher's 3.16 mean.
13. **World-model selection adds ~0.3 boxes on top of goal conditioning** (N1, 2026-12-05).
    - p-goal with 1 candidate (no selection) gets 2.68. On the same 100 episodes, 16 candidates get 2.99 (inside
      N2). Dropping selection costs −0.31 [−0.57, −0.05].
    - Against S4 the difference is −0.54, but S4 was a high draw (finding 12).
    - Even without selection, p-goal beats e9 by +0.66 [+0.35, +0.97] on those episodes.
    - So of the ≈ +1.0 over e9 there, about two thirds comes from the policy following the subgoals and one third
      from choosing among 16 samples with the world model.

## 4. Status at 2026-12-05 10:50 EST
- **The overnight queue (§6) finished without errors.** It ran 2026-12-05 01:02 → 10:03 EST:
  - training: 01:02 → 06:37, 5h34m;
  - N5: 8 min;
  - N4: 1h04m;
  - N1: 3.5 min;
  - N2: 1h04m;
  - N3: 1h05m.
- **Results.** All recorded in §2 and in findings 10–13.
  - The contamination question is answered: yes (finding 11).
  - The best system is p-goal + every-80 + goal-fwd at 3.012 (finding 12).
- **Nothing is running or scheduled.** The generator retraining direction is still the user's decision (§5).
- **Policies.**
  - Trained: p-goal, p-goal-fail and p-goal-fail-clean (§2).
  - p-goal-fail carries the contamination, so further runs should use p-goal or p-goal-fail-clean. This is
    recommended; the user has not confirmed it.
  - Generator v3 is set aside (finding 8).
- **Screens** (2026-12-04 23:00 → 2026-12-05 00:20 EST). Done: S1, S3, S4, S6, S10, S12 (§2, findings 9–10).
  - S8 and S9 (endpoint controls) were dropped from the overnight queue at 01:00.
  - S7 and S11 are deferred (§7).
- **Code** (2026-12-05 10:30 EST): `planning.compare --metric final_count|success`. It compares the secondary
  metrics the same way as max placed; the default output is unchanged.
- **Code** (2026-12-05 00:40 EST): `train_policy_gc --kf-exclude`, which skips `--kf-data` episodes whose condition
  contains a given string.
  - Smoke test, 200 steps: with `early_release+ offset+ weak_grip+ sweep` it keeps 1,608 of 3,216 `scripted-train`
    episodes (0.47 M train anchors) and all 6,372 `fail-allpos` episodes, whose conditions say `:any`.
  - `train_generator --exclude` with the same strings (plus `shuffled_order`): smoke-tested, 20 steps.
- **Goal files** (2026-12-05 00:35 EST), derived from the every-80 file, i.e. the same reference runs. Each
  `goals.json` records its rule. Not used, since the spacing sweep was dropped (§5).
  - `dataset/goals/scripted-val300-every160-from80`: subgoals at multiples of 160 plus the last one, 9.8 per scene.
  - `dataset/goals/scripted-val300-stages-from80`: the 4 stage frames, the first step with k boxes placed.
  - Both run under goal-fwd (smoke test: 1 scene, 400 steps).
- **Reference runs are deterministic.** `goals.py --every 40` on 2 scenes reproduces the every-80 frames at the
  shared steps to within 1 pixel level (EGL jitter). 2 scenes took 7 s with 2 workers.

## 5. Next step: combine the generator with the goal policy (discussion 2026-12-05 00:50 EST, not decided)
The user's conclusions (2026-12-05 00:25 EST):
- clean goal conditioning works;
- goal conditioning with failure data is slightly worse, but still far better than no goal input;
- generator subgoals erase the gain;
- next: combine the generator and goal conditioning in training. The suspected cause is a distribution mismatch
  between the generator's training states (scripted) and the states the policy actually visits.

Two notes on the evidence:
- **"Failure data is slightly worse"** is the direction in both pairs (−0.19 with every-80, −0.11 with v2), but
  neither is resolved at n = 100. p-goal-fail vs p-goal at 900 episodes (tonight, §6) resolves ~0.1.
  - **Answered 2026-12-05.** p-goal-fail is worse at 900 (−0.12). The cause is the placement-specific
    conditions. The clean version ties p-goal; its failure data neither helps nor hurts with every-80 subgoals
    (finding 11).
- **"The generator helped the course policy"** was a tie (finding 10). The asymmetry is between the generator as a
  scoring target (≈ every-80 frames) and as a policy input (much worse). That fits the mismatch hypothesis: v2 is
  wrong on 23% / 48% of the deployed policy's blocks (before / after the first failure), and a goal policy executes
  wrong goals.

### Option 1: relabel the goal policy's own states (DAgger for the generator)
The user's proposal: run p-goal (guided by the every-80 frames), record its states, label each with the keyframe the
expert should go to next using hand-written rules on privileged state, and train the generator on them. The
recovery logic is the point: after a slip, the next keyframe is above the dropped box; after a crooked placement, the
subgoal moves to the tower centre. This attacks H1 directly. Four refinements:

1. **Collect mainly with the deployed loop: p-goal + the current generator.**
   - Its states are exactly where the generator fails: stuck on wrong subgoals, failed grasps.
   - p-goal + every-80 mostly visits good states: failures in 64% of episodes vs 85%, and they come later.
   - Mix in some every-80-guided episodes for coverage. Every-80 frames for train scenes come from
     `goals.py --split train`.
   - Iterate 2–3 rounds: collect with the current generator → relabel → retrain → collect with the new one.
2. **The label needs a goal latent, not just a type.** The latent is the encoded image of the target state.
   - **Rules + ghost render** (the user's version). Rules choose the target type and the hand pose (and the held
     box's pose). Then render the current scene with the hand moved there and encode it. `evaluate.ghost_state`
     already builds such a scene for videos. Cheap and fully controllable.
   - **Scripted-controller rollout** (alternative). Restore the saved state, run the controller with `+recover`
     to its next phase boundary, render and encode. The labels then follow v2's keyframe definition by
     construction. First check that the controller can start from an arbitrary mid-episode state.
3. **Avoid conflicts with the existing keyframes.** If the new labels follow a different definition from the
   scripted keyframes, near-identical states get different targets and the generator averages them.
   - Write the rules to reproduce the controller's targets: the same offsets (pre_descend = hand at the descend
     height above the box centre, …) and the same type order.
   - Validate on scripted episodes before any policy data. Apply the rules to scripted states and require ≥ 95% type
     agreement with the recorded keyframes, and a goal error near v2's 0.003.
   - Only then label policy states. The recovery rules (dropped box, crooked box) extend the same definition to
     states the controller never visited.
   - The new subgoals replace the every-80 frames at deployment. They don't need to agree with those frames.
4. **Cost.** It needs `evaluate.py --save-states`, the labeler and its validation (§7, DAgger tools): about a day
   of work. Collection and relabelling then take a few hours, mostly CPU plus one render process.

### Option 2: one clean dataset for both
The user's proposal: train the goal policy and the generator on exactly the same data (normal + failures), without
`scripted-train`'s placement-2-only conditions, which may also explain p-goal-fail's deficit. Refinements:

1. **"Exactly the same" works only without the BC half.** The generator needs keyframe labels, and only scripted
   data has them.
   - **(2a)** Policy = BC + clean scripted; generator = the clean scripted part. Same as p-goal-fail except the
     dropped conditions.
   - **(2b)** Both scripted-only. Same states and same expert for both, and that is also the expert behind the
     every-80 frames. But the policy loses the 3.24 M BC anchors.
2. **"Clean"** = drop `early_release+`, `offset+`, `weak_grip+` and `sweep`. That leaves 1,608 of 3,216 episodes of
   `scripted-train` (nominal, iid noise, vary, shuffled_order). Failures then come from `fail-allpos`, plus natural
   ones under iid noise.
3. **What it can show:** whether the placement-2 data caused p-goal-fail's deficit. If p-goal-fail ≈ p-goal at 900 tonight,
   there is no deficit to explain, and (2a) is simply the clean "failure data" cell of the 2×2.
   - **Done 2026-12-05.** (2a)'s policy is p-goal-fail-clean. The placement data did cause the deficit (finding 11).
     p-goal-fail-clean is now the clean "failure data" cell of the 2×2.
   - (2a)'s generator (`scripted-train` minus the same conditions) has not been trained.
4. **What it cannot show.** Same data alone doesn't couple the two models:
   - the policy still learns hindsight goals Δ ~ U{1..24} blocks while the generator outputs next keyframes;
   - the generator still sees only scripted states.
   - p-goal-fail (half scripted) already shows how much "policy states look more scripted" buys: `unfamiliar_input`
     0.24 → 0.16, wrong subgoals 23 → 21% / 48 → 43%, and no score gain (S3).
5. **Option 2+ couples them in training.**
   - For scripted frames, sometimes use the true next keyframe latent as the goal. It is available from
     `next_kf.npy` + `kf_z.npy`.
   - Sometimes use the generator's own prediction on that frame (precomputed), so the policy learns what generator
     goals mean and how much to trust them.
   - Needs a goal-mode option in `train_policy_gc` (not implemented). Worth it only if accurate keyframe-type goals
     work (U1).

### Option 3 (new): a generator for coarser goals
- **When.** If the policy follows coarse goals well (every-160, stages), then instead of the next keyframe, train the
  generator to predict:
  - the expert's latent ~16 blocks ahead, or
  - the next stage (the tower with one more box).
- **Why.**
  - Coarse goals forgive localization errors of a few cm, and `goal_off_box` is the dominant error now.
  - The targets exist in any expert data, BC included, so no keyframe labels are needed.
- **Risk:** multimodal futures average into blurry goals.
- The spacing sweep that would have tested coarse goals was dropped (2026-12-05 01:00 EST). So this option has no
  supporting data.

### Status of these options
**None is decided** (user, 2026-12-05 01:00 EST): the user is still thinking about how to retrain the generator.
- Nothing above is scheduled.
- The every-40 / every-160 / stage-goal comparisons are dropped. The user's view: denser subgoals are better, with no
  suspense.
- Tonight answers only one question: is p-goal-fail's deficit caused by contamination from the placement-specific
  failure data (§6)?

## 6. Overnight queue 2026-12-05 01:02 → 10:03 EST (done): is the failure data contaminated?
**Outcome (2026-12-05 10:50 EST).** Yes. The 900-episode results:

| policy | max | final | success |
|---|---|---|---|
| p-goal | 3.012 | 2.354 | 32.2% |
| p-goal-fail | 2.888 | 2.128 | 23.4% |
| p-goal-fail-clean | 2.950 | 2.352 | 29.9% |

- p-goal-fail is resolved worse than p-goal on all three metrics.
- Clean ties p-goal on all three. On final and success it is resolved better than p-goal-fail.
- The extra failures sit at 1 box placed, where the removed conditions were injected.
- Of the interpretation rows below, the first one holds. On max, clean sits in the middle and is not resolved.
- Details: finding 11.
- Side results:
  - the screens were high draws (finding 12);
  - world-model selection is worth ~0.3 (finding 13);
  - v2 still erases the gain with the clean policy (finding 10).

**Question.** p-goal-fail trails p-goal by −0.19 [−0.45, +0.07] (S1 vs S4, n = 100, not resolved). Is that caused by
`scripted-train`'s placement-specific conditions? Those are early_release / offset / weak_grip only at placement 2,
and sweep only at placement 3.

**Design.** p-goal-fail-clean = p-goal-fail minus those four conditions; everything else is equal (§5, option 2a):
- BC 0.5 + `scripted-train` 0.2 + `fail-allpos` 0.3;
- the same recipe and seed.

Three policies are compared on the same 900 episodes with every-80 subgoals and goal-fwd:

| result | meaning |
|---|---|
| clean ≈ p-goal, and both > p-goal-fail | the placement-specific data was the problem |
| clean ≈ p-goal-fail < p-goal | not those conditions. The cost comes from the rest of the failure mix, half the BC exposure, or mixing two experts. Separating these needs another run |
| all three within ~0.1 | no measurable cost; the −0.19 at n = 100 was noise |

**Added to the user's list.** Run 4 is at 900 episodes instead of 100.
- At n = 100 the paired CI is ±0.27, too wide for an effect of ~0.2. At 900 it is ±0.1.
- The 900 run contains the first 100 scenes × seed 0, so the 100-episode comparison with S1/S4 comes for free.
- Cost: +59 min.

**Order and timing.** Each step starts when the previous one ends; paste all blocks at once. A failed run does not
stop the next one.

| order | # (user's list) | run | policy | subgoals, planner | episodes | time |
|---|---|---|---|---|---|---|
| 1st | (training) | `checkpoints/policy/p-goal-fail-clean` | | | | ~5.5 h, ends ≈ 06:35 |
| 2nd | 5 | `kf-v2-min-pgoal-fail-clean-100` | p-goal-fail-clean | v2 generator, `min` | 100 | ~9 min |
| 3rd | 4 | `gfwd-pgoal-fail-clean-cond-900` | p-goal-fail-clean | every-80, goal-fwd | 900 | ~68 min |
| 4th | 1 | `gfwd-pgoal-cond-c1-100` | p-goal | every-80, goal-fwd, `candidates` 1 (no world-model selection) | 100 | ~6 min |
| 5th | 2 | `gfwd-pgoal-cond-900` | p-goal | every-80, goal-fwd | 900 | ~68 min |
| 6th | 3 | `gfwd-pgoal-fail-cond-900` | p-goal-fail | every-80, goal-fwd | 900 | ~68 min |

Expected end ≈ 2026-12-05 10:20 EST. The new policy's runs come first, so its answer is ready earliest.

```bash
# Training: p-goal-fail-clean (~5.5 h), p-goal-fail's recipe and mix (BC 0.5 + scripted-train 0.2 + fail-allpos 0.3) minus scripted-train's placement-specific conditions
$PY -m assignment.training.training.train_policy_gc --out checkpoints/policy/p-goal-fail-clean \
  --cache dataset/derived/jepa-cache-4cube-20k --latents dataset/derived/latents-smwm-c3 \
  --kf-data dataset/keyframes/scripted-train-latents dataset/keyframes/fail-allpos-latents \
  --bc-weight 0.5 --kf-weights 0.2 0.3 --kf-exclude early_release+ offset+ weak_grip+ sweep
```
```bash
# 5, kf-v2-min-pgoal-fail-clean-100: generator v2 + p-goal-fail-clean conditioned on g1, min scoring (compare with S3 and S12)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal-fail-clean/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind keyframe \
  --generator checkpoints/keyframe/generator-v2/generator.pt \
  --scenes 100 --sample-seeds 0 --block-log --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"score":"min","policy_goal":true}' \
  --run-name kf-v2-min-pgoal-fail-clean-100 2>&1 | tee planning_eval/kf-v2-min-pgoal-fail-clean-100.out
```
```bash
# 4, gfwd-pgoal-fail-clean-cond-900: p-goal-fail-clean conditioned on every-80 subgoals, goal-fwd, full benchmark (contains the 100-episode screen)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal-fail-clean/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind goal-fwd \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name gfwd-pgoal-fail-clean-cond-900 2>&1 | tee planning_eval/gfwd-pgoal-fail-clean-cond-900.out
```
```bash
# 1, gfwd-pgoal-cond-c1-100: p-goal conditioned on every-80 subgoals, one candidate (no world-model selection); compare with S4
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind goal-fwd \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 100 --sample-seeds 0 --block-log --videos 4 \
  --configs '{"candidates":1,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name gfwd-pgoal-cond-c1-100 2>&1 | tee planning_eval/gfwd-pgoal-cond-c1-100.out
```
```bash
# 2, gfwd-pgoal-cond-900: p-goal conditioned on every-80 subgoals, goal-fwd, full benchmark (the best system so far)
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind goal-fwd \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name gfwd-pgoal-cond-900 2>&1 | tee planning_eval/gfwd-pgoal-cond-900.out
```
```bash
# 3, gfwd-pgoal-fail-cond-900: p-goal-fail conditioned on every-80 subgoals, goal-fwd, full benchmark
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal-fail/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind goal-fwd \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name gfwd-pgoal-fail-cond-900 2>&1 | tee planning_eval/gfwd-pgoal-fail-cond-900.out
```

**What to check in the training log** (`checkpoints/policy/p-goal-fail-clean/train.log`, TensorBoard) before
reading the evals:
- `loss_bc` on val, vs p-goal-fail's 0.2386 and p-goal's 0.2356. The BC share is unchanged, so it should land near
  0.2386.
- Post-failure goal use, `mse_all_cond_kf1_post` vs `mse_all_uncond_kf1_post`, vs p-goal-fail's 0.149 / 0.195.
  `kf1` is `fail-allpos`, unchanged.

**Analysis, run 2026-12-05 10:25–10:45 EST** (seconds each). Results: §2 and findings 10–13.
```bash
# Early read (ready ≈ 07:45): p-goal-fail-clean on the 100 screened episodes, paired with p-goal (S4) and p-goal-fail (S1)
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-100 gfwd-pgoal-fail-cond-100 gfwd-pgoal-fail-clean-cond-900
```
```bash
# The contamination question at 900 episodes: p-goal vs p-goal-fail vs p-goal-fail-clean, paired
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-fail-cond-900 gfwd-pgoal-fail-clean-cond-900
```
```bash
# The same pair with p-goal-fail as the reference: did removing the placement-specific conditions help?
$PY -m assignment.training.planning.compare gfwd-pgoal-fail-cond-900 gfwd-pgoal-fail-clean-cond-900
```
```bash
# Against the course policy (e9) on the full benchmark
$PY -m assignment.training.planning.compare e9-goal-fwd-c16-300 gfwd-pgoal-cond-900 gfwd-pgoal-fail-cond-900 \
  gfwd-pgoal-fail-clean-cond-900
```
```bash
# Generator v2 with the three goal policies (100 episodes each)
$PY -m assignment.training.planning.compare kf-v2-min-900 kf-v2-min-pgoal-100 kf-v2-min-pgoal-fail-100 \
  kf-v2-min-pgoal-fail-clean-100
```
```bash
# World-model selection with p-goal: 16 candidates (S4) vs 1 candidate
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-100 gfwd-pgoal-cond-c1-100
```
```bash
# Where first failures happen and recovery after them, the three policies at 900 episodes
$PY -m assignment.training.subgoal.failure_table gfwd-pgoal-cond-900 gfwd-pgoal-fail-cond-900 gfwd-pgoal-fail-clean-cond-900
```
```bash
# Secondary metric: boxes still stacked at the end, the three policies, paired (added 2026-12-05)
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-fail-cond-900 gfwd-pgoal-fail-clean-cond-900 \
  --metric final_count
```
```bash
# Secondary metric: all 4 boxes stacked at the end, the three policies, paired
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-fail-cond-900 gfwd-pgoal-fail-clean-cond-900 \
  --metric success
```
```bash
# Replicate check: the screens S4 / S1 against the same 100 episodes inside the 900-episode runs
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-100 gfwd-pgoal-cond-900 gfwd-pgoal-fail-cond-900
```
```bash
# World-model selection against the same episodes inside the 900-episode p-goal run (S4 was a high draw)
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 gfwd-pgoal-cond-c1-100
```
```bash
# Goal conditioning without world-model selection against the course planner e9
$PY -m assignment.training.planning.compare e9-goal-fwd-c16-300 gfwd-pgoal-cond-c1-100
```
```bash
# How often v2's subgoals are physically wrong, with each of the three goal policies
$PY -m assignment.training.subgoal.analyze_blocks planning_eval/kf-v2-min-pgoal-100 \
  planning_eval/kf-v2-min-pgoal-fail-100 planning_eval/kf-v2-min-pgoal-fail-clean-100
```
- The event rates per episode and the first-failure types (finding 11) came from a one-off read of each run's
  `report.json`. They use `summary.event_totals` and the first `grasp_failure` / `drop` / `collapse` /
  `ground_fall` event in each episode's `events`. No script is kept in the repo.

## 7. Planned, not yet scheduled
- **Generator retraining (options 1 / 2 / 2+ / 3, §5): not decided**; the user is thinking it over
  (2026-12-05 01:00 EST). Everything in this group is an idea, not a plan.
- **Reference-keyframe test (U1)**, an idea: add `goals.py --keyframes` (the same reference runs, one frame at each
  phase boundary of the 8 kept types), then run p-goal + goal-fwd on it and compare with S4.
- **Option 1 tools:**
  - `evaluate.py --save-states`;
  - the keyframe labeler (rules + ghost render, or a scripted-controller rollout) and its validation on scripted
    episodes;
  - DAgger rounds for the generator.
- **Option 2+:** a goal mode in `train_policy_gc` that uses the true next keyframe and/or the generator's
  prediction as the goal on scripted frames.
- **Option 3:** a generator target of "the expert's latent ~16 blocks ahead" or "the next stage".
- **Deferred from the 2026-12-04 plan** (same command pattern as the screens). Most name p-goal-fail. Since
  finding 11, any of them that still matters should use p-goal or p-goal-fail-clean instead:
  - S7 `goal-pgoal-fail-cond-100` (endpoint, p-goal-fail);
  - S11 `kf-v2-10t-min-pgoal-fail-100` (10 types);
  - at 900: `kf-v2-min-pgoal-fail-900`, `kf-v2-min-pgoal-900`, `gfwd-pgoal-fail-uncond-900`, `gfwd-pgoal-uncond-900`;
  - guidance 2: `gfwd-pgoal-fail-cond-w2-900`;
  - `goal-pgoal-fail-cond-900`.
- **The 2×2 at 900 episodes** (an idea, 2026-12-05).
  - Goal cells: done, p-goal 3.012 and p-goal-fail-clean 2.950.
  - Null-goal cells: done only at 100, for p-goal-fail (S10, 1.91).
  - What would complete it: `gfwd-pgoal-uncond-900` and `gfwd-pgoal-fail-clean-uncond-900`, the same networks
    with the null goal.
- **`min` vs `fwd`**, decided again once the policy and generator are chosen.
- **Generator v3** (all of scripted-train + fail-allpos, 2:3): set aside after finding 8. If a generator ever trains
  next to another GPU job, chunk the cdist in `train_generator.evaluate` with `bank.nearest`: its 3.4 GB peak ran
  out of memory next to p-goal-fail (2026-12-04 22:05 EST).
- **Keyframe labels for the teacher's BC rollouts**, so the generator could use p-goal-fail's full data: needs a
  phase detector and a re-simulation of the teacher episodes. Not implemented.
- **Optional** `p-base` (`--goal-dim 0`): the variance of retraining the policy. S10 partly covers it.
- **Generator with intervened-attempt keyframes masked**: not implemented.
- **Keyframe goals + generator-agnostic perturbations** for policy training (temporal jitter, adjacent-type confusion,
  same-scene cross-episode keyframes): discussed 2026-12-04; related to option 2+.

## 8. Decisions log
- **2026-12-03 to 2026-12-04.** v1 → v2 (drop the two midpoints, second head) → v2-10t. 900-episode runs: all tied
  with e9; `hold_weight` hurts.
- **2026-12-04.** Main line = goal-conditioned policy (goal dropout + CFG) plus failure data, as a clean 2×2. Generator
  work (v3 / DAgger) is secondary.
- **2026-12-04.** Failure interventions re-collected at every placement (`:any`), with a new mode `miss_grasp`.
- **2026-12-04.** v3 = v2 recipe (8 types, 2 heads, `failed_weight` 0.5, seed 0), only the data changes; this is the
  clean H2 test.
- **2026-12-04.** The batch of ten 900-episode keyframe runs was planned for 2026-12-04 ≈ 23:00 → 2026-12-05
  ≈ 10:30 EST. Replaced at 22:00 EST, see the next entries.
- **2026-12-04 22:00 EST (user).** First 100-episode screens for three questions (v3 vs v2 with the course policy;
  goal policies without a generator; generator + p-goal-fail), then targeted 900-episode runs (the 2026-12-04 plan, since replaced by the overnight queue).
- **2026-12-04 22:00 EST (user).** Scoring: `min` with a generator; goal-fwd without one, with the endpoint score as
  control. `fwd` is decided later.
- **2026-12-04 22:00 EST (recommended, user to confirm).** v3 data = the scripted part of p-goal-fail's mix at the
  same ratio (`--weights 2 3`). The BC half cannot be added (no keyframe labels). v3 uses 8 types only; a 10-type
  version only if screen S11 asks for it.
- **2026-12-04 22:55 EST (recommended, user to confirm).** Skip v3 tonight. v2 on `fail-allpos` val has
  `type_acc_post` 0.976 vs 0.979 on its own val, so H2 is refuted offline (finding 8). The v3 slots go to p-goal
  + v2 (S12, F9) and guidance 2 (F10). The v3 commands were dropped from the memo in the 2026-12-05 rewrite (same pattern as v2).
- **2026-12-04 23:35 EST (user).** For now, accept that goal conditioning made the policy clearly better (S1, S4:
  +1.0 to +1.2 boxes vs e9 on the same subgoal images). The subgoal images are not a confound, since e9 used them
  too. S6 (code/env check) and S10 (same network, null goal) still have to confirm it.
- **2026-12-05 00:25 EST (user).** Conclusions from the screens:
  - clean goal conditioning works;
  - goal conditioning with failure data is slightly worse (to be confirmed at 900);
  - generator subgoals erase the gain.
  Next: couple the generator and goal conditioning in training. The candidates are option 1 (relabel the policy's
  states) and option 2 (one clean dataset for both), §5.
- **2026-12-05 00:55 EST (proposed, superseded at 01:00).** An overnight queue with a spacing sweep, endpoint
  controls, generator-clean and p-goal-fail-clean.
- **2026-12-05 01:00 EST (user).** Generator retraining is not decided (§5). The spacing sweep is dropped: denser
  subgoals are better, no suspense. Tonight answers only the contamination question:
  - train p-goal-fail-clean;
  - then p-goal with no world-model selection (100);
  - p-goal and p-goal-fail at 900;
  - p-goal-fail-clean with every-80 and with v2.
  Claude added: p-goal-fail-clean with every-80 runs at 900 instead of 100, because n = 100 cannot resolve ~0.2
  (§6).
- **2026-12-05 01:02 → 10:03 EST.** The overnight queue ran as pasted. All six steps finished.
- **2026-12-05 10:50 EST (Claude's reading of the results; the user has not confirmed it).**
  - The failure data was contaminated: p-goal-fail's deficit comes from `scripted-train`'s placement-specific
    conditions (finding 11).
  - The clean failure data is neutral with every-80 subgoals.
  - Best system: p-goal + every-80 + goal-fwd, 3.012 at 900.
  - Recommended: drop p-goal-fail from further runs; use p-goal-fail-clean as the failure-data cell.
  - Generator retraining (§5) stays undecided.
