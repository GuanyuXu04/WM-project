# Closed-loop subgoals: privileged rule subgoaler, identity test, oracle runs and DAgger data

Stages 1–3 of the closed-loop subgoal plan. A privileged **rule subgoaler** re-derives the phase of the
pick-and-place cycle from the simulator state every block and names the next two keyframes (g1, g2). Their
images are **synthesized kinematically** (S1) and encoded with the frozen JEPA encoder. The rule latents can
drive the p-goal planner as an oracle (`--kind rule`), label any other run (`--rule-labels`), and be saved
as training data for the subgoal network (`--save-latents` + `subgoal.pack`). The rules use privileged
state and run only inside the evaluator. The test-time system is the subgoal network (`--kind subgoal`).

## Files

| file | what |
|---|---|
| `assignment/training/subgoal/rules.py` | predicates, `classify` (per-block phase with hysteresis), `target_spec` / `subgoal_specs` (target configurations), `compose` + `render_tiled` (S1 synthesis), `RuleSubgoaler` (online, one per episode) |
| `assignment/training/subgoal/grasp_postures.py` | `grasp_profile(env, i)`, a copy of `VariedBoxController.select`'s grasp profile; the posture calibration script → `checkpoints/rules/grasp_postures.json` |
| `assignment/training/subgoal/rules_check.py` | offline identity test on recorded scripted episodes (R1) |
| `assignment/training/subgoal/pack.py` | merges `--save-latents` folders into `subgoal-data-v1` |
| `assignment/training/planning/agent.py` | `ExternalSubgoalAgent`: planner driven by external (g1, g2) |
| `assignment/training/planning/vec.py` | `observe_batch(agents, zs, subgoals=None)`, batched subgoal-network prediction |
| `assignment/training/planning/evaluate.py` | kinds `rule` / `subgoal`, `--rule-labels`, `--postures`, `--save-latents`, `--subgoal-net` |
| `tests/test_rules.py` | profile equality with the controller for all 18 box specs; classification on constructed privileged rows; composition |

## The rules (per block, first match wins)

Predicates come from the last privileged rows (`env.history`). Each is debounced: true in ≥ 3 of the
last 5 control steps.
- held = `signals.row_lifted`; grip = `signals.row_hand_parts` ≥ 2 parts including the thumb.
- tower = the table-rooted support component in the goal zone. Unlike `signals.tower`, it does not
  require the boxes to be free of the hand. A hand touching the base would otherwise empty the whole tower.
- pending = resting on a tower box, last hand contact ≤ 20 steps ago.
- tipped = tilted > 25° (`Bands.tip_deg`; a cube on any face is upright), not in the hand, not on the tower.
- lost = ground contact, off the table, or tipped where it cannot be re-grasped: not resting on the table, or
  touching a tower box (wedged or leaning; grasping it would pull the tower down).
- **Tipped boxes (rules v2, 2026-12-07).** A tipped box resting on the table away from the tower is
  re-grasped after every upright box. It is handled at its height as it lies (its size along the body axis
  closest to vertical): clearance, grasp posture (`grasp_postures.json` entry of a box that height) and the
  place target use it, and the synthesized place keyframes keep it on its side (`rules.rest_quat`).
  Rules v1 skipped every tipped box as lost; `--rule-bands '{"retry_tipped": false}'` skips them again (heights
  and place orientations stay v2's, identical to v1 while no box lies on a side).
- Box order = controller order (height, −mass), upright boxes before tipped ones.

| # | condition | g1 → g2 |
|---|---|---|
| 1 | a box held, or gripped off the tower: the active box. Over the live top box (≤ 1.5 cm xy) / at clearance / lower | pre_release → pre_retreat / pre_lower → pre_release / pre_transport → pre_lower |
| 1' | gripped but still resting on the table | pre_lift while the fingers still move (> 0.03 rad per block), then pre_transport |
| 2 | the hand is on the box at the top of the tower (or on a box resting on it) | pre_retreat until the fingers are open (mean flexion error < 0.06 rad), then pre_return → pre_descend(next) |
| 0 | every box is placed or lost | pre_return (terminal, g2 invalid); pre_retreat first if the fingers are still opening at the tower |
| 3 | hand touching a tower box, or low (≥ 4 cm below the return height) within 6 cm of the tower top | pre_retreat while opening around the top box, else pre_return → pre_descend(next) |
| 4 | the active box = first in order not placed / pending / lost (upright before tipped): wrist ≤ 7 mm from the grasp pose, or the fingers touching it at grasp height / grasp point ≤ 1.5 cm xy at or below clearance / else | pre_lift → pre_transport / pre_close → pre_lift / pre_descend → pre_close |

- **Hysteresis.** A forward transition (later stage, or pre_return → pre_descend) is immediate. A backward
  one needs 2 consecutive blocks. Thresholds have enter/stay bands (`rules.Bands`).
- **No phase memory.** There are no retry counters or latched pointers, so recovery (drop, failed grasp,
  collapse, crooked placement) comes from re-evaluating the state. The old `scripted.py:55` recover() bug
  is not reproduced: candidates are recomputed from the state every block.
- **Never release early.** Release-type goals (pre_retreat) require support contact.
- **Targets** follow `FeedbackStackController`:
  - clearance = max(.18, top + h + .06) for the box centre;
  - wrist = p − R·center;
  - return height = clearance + .04;
  - place target = the live top box (or the zone centre).
- **Postures.** Closed hands and box-in-hand offsets use the calibrated medians, or the live posture and
  offset while the box is gripped.
- **Events** (logging and flags only): drop, grasp_fail, collapse, misplaced, hand_tower, lost, tipped
  (came to rest tipped where it can be re-grasped), stall (> 40 blocks with the same g1). A box that tips
  in the air logs lost and then tipped once it rests on the table.
- **Tuning.** `evaluate.py --rule-bands JSON` overrides any `rules.Bands` field for one run (recorded in
  `report.json` as `rule_bands`).
- **Variants without privileged choices** (2026-12-10; MEMO F15–F18). The defaults are rules v2 (R2d).
  - `order`: `controller` = (height, −mass), the default. `nearest` = the table box nearest the hand's grasp
    point; when the two nearest are within `order_tie` (5 cm), take the one with smaller y. `short_nearest` =
    short boxes (as they lie) first, then nearest. Mass is barely in the latent; positions near the hand are.
  - `design`: `kf8` = the 8 types above, the default. `pp4` = approach, grasp, carry, place. `pp2` = grasp,
    place (`rules.pp_decision`).
    - The pp designs reuse the type names: pre_descend = approach, pre_transport = grasp keyframe (box raised
      `lift_kf` = 3 cm in the closed hand), pre_lower = carry, pre_return = place keyframe (box on the tower,
      hand open and raised `raise_kf` = 4 cm).
    - Place mode: from a gripped box lifted to lift_kf − 5 mm, until the box rests on the tower and the open
      hand is back up near the place keyframe.
  - Example: `--rule-bands '{"design": "pp4", "order": "nearest"}'`.
  - `switching`: `v2` = the tests above (the default). `v3` = every kf8 switch fires once its keyframe is
    reached, judged on what the image shows (MEMO F20, F21):
    - grasp pose within `grasp_pose3` (1.2 cm);
    - lift (pre_transport) once the finger closure (0 = open profile, 1 = calibrated closed-on-box posture)
      is ≥ `closed` (0.85 to enter, 0.70 to stay), with no contact grip test;
    - closed beside the box without holding it → pre_close ("reopen", retry);
    - a held box whose bottom is within `set_down` (6 mm) of the tower top → release;
    - released once the closure is ≤ `opened` (0.5), not fully open.
    - Thresholds come from c0: carried boxes sit at closure 0.84–0.95 (p5), v2's lift switch at a median of
      0.98, its release at 0.26.
  - `switching: v3.1` = v3 plus latent progress (MEMO F23, F24). d = ‖z − g1‖² / gap2 of the target emitted in
    the previous block, computed from the encoder latents in the main process and passed to the env worker with
    the "act" message (one block late, as the agent would at deployment). Logged as `rule_reach_d`.
    - d < `reach_d` (0.03), or no progress for `converge_blocks` (3) with d < `converge_d` (0.15): advance to
      the next keyframe. The advance is latched while the state test is one stage behind.
    - No progress for `watchdog_blocks` (15) with d ≥ 0.15 in a grasp phase: back off one keyframe
      (pre_close → pre_descend, pre_lift / pre_transport → pre_close).
    - Excluded: a gripped pre_lift, whose target is the live hand; it lifts once the fingers stop closing. For
      pre_release, "reached" does not count (only "converged" does).
    - `--save-latents` also stores the state-only decision (`type1_raw`, `box1_raw`) for a frame-wise
      classifier. `pack` records `rule_bands` and refuses to merge folders labelled with different bands.
  - Settled 2026-12-10 (O1–O6): `order: short_nearest` with kf8. Under nearest, the policy stalls on tall boxes
    first; pp4 / pp2 double the grasp failures.
- **Flags.** bit0 = a failure event happened earlier in the episode. bit1 = recovering: the active box had a
  failure, or the hand-agnostic tower is below its maximum. bit2 = driven by a subgoal network.

**Synthesis (S1).** One persistent scratch `MjData` per episode:
1. `mj_copyData` from the live data;
2. set the wrist and finger qpos, and the moved box (in the hand, or on the tower);
3. run kinematics only (`mj_kinematics`, `mj_comPos`, `mj_camlight`);
4. render front|side with the env's own 128 px renderer and `visual_options`.

The live state is never touched. Re-rendering happens only when a spec changes (type, box, target rounded
to 5 mm, fingers to 0.05 rad) or when a box the specs do not move changes (> 5 mm / 3°). Cost: 0.6 ms per
block, against 12 ms of physics per block (measured).

## Evaluator flags

- `--kind rule`: the planner (`ExternalSubgoalAgent`, 'min' scoring by default) follows the rule (g1, g2)
  latents.
  - The changed goal frames are encoded in a second fixed-size batch (2 × envs) and cached per slot.
  - Config keys: `score` (`min` | `fwd`), `fwd_bonus`, `fwd_start`, `policy_goal_source` (`g1` | `g2`).
  - Plus the usual `candidates`, `generate`, `execute`, `policy_goal`.
- `--kind subgoal --subgoal-net PATH`: the subgoal network predicts (g1, g2) from the last C latents,
  batched over episodes.
- `--rule-labels` (any planner kind): rule fields in the block log. The planner's active subgoal is
  compared with the rule g1:
  - `rule_d1` (and `rule_d2`) in gap2 units, per block;
  - `rule_dist` per episode;
  - a summary line in `result.txt`.
  It is bit-neutral: under `--msaa 2`, goal-fwd runs with and without it are identical.
- `--save-latents DIR` (implies rule labels) writes:
  - per episode, `DIR/parts/scene_{seed}_s{ss}.npz`:
    - `z, g1, g2, driver_goal` (T, 192) f16;
    - `g2_valid` bool;
    - `type1, type2, box1, box2, placed` i8;
    - `flags` u16;
    - `step` i32;
    - `qpos` f32 (T, 53);
  - `DIR/manifest.jsonl` (one line per finished episode) and `DIR/info.json` (encoder, gap2, policy,
    config).
- `subgoal.pack DIR... --out OUT` writes flat `z g1 g2 g2_valid type1 type2 box1 flags episode` arrays, the
  extras `box2 placed step driver_goal qpos`, and `index.json`. The index has schema `subgoal-data-v1`, and
  each episode has id, scene_seed, sample_seed, split = `labels.gen_split`, condition, start and length.
- Block-log rows still start with `{"step": …, "placed": …` (`failure_table` depends on it). The rule
  record is under `rule`.
- Videos: the SUBGOAL row shows the synthesized g1 at video resolution. The panel names g1/g2, the rule
  that fired and any events.

## Runbook

`PY=~/miniconda3/envs/cis6280/bin/python`. Run in this order: R0 → R1 (gate) → R2 → R3 (ceiling) → C0.

```bash
# R0  grasp postures from the scripted keyframes (~1 s; required by every rule run)
$PY -m assignment.training.subgoal.grasp_postures \
  --data dataset/keyframes/scripted-train-latents --out checkpoints/rules/grasp_postures.json
```

```bash
# R1  identity test: all gen-val episodes of scripted-train (288) and fail-allpos (672), ~10 min, one GPU process
$PY -m assignment.training.subgoal.rules_check --out planning_eval/rules-check 2>&1 | tee planning_eval/rules-check.out
```
- Gate (nominal+recover): type agreement ≥ 95%, S1 median ≤ 0.05, p90 ≤ 0.15 gap2.
- `report.txt` breaks the result down by condition and by label type, before and after the first failure,
  with the confusion matrix and the two reference scales:
  - current frame as the goal;
  - the real keyframe vs its neighbouring blocks.
- `images/` holds now | synthesized | real triptychs.
- Post-failure agreement is expected to be low: after a drop the rules retry at once, while the scripted
  controller first retreats.

```bash
# R2  rule-oracle tuning on 100 train-split scenes from 220000 (seeds 220000-220121), sample seed 0;
#     three variants (min/g1, fwd, policy goal g2) at ~8 min each
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 220000 --scenes 100 --sample-seeds 0 --block-log --videos 6 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
            '{"candidates":16,"generate":16,"execute":1,"policy_goal":true,"score":"fwd"}' \
            '{"candidates":16,"generate":16,"execute":1,"policy_goal":true,"policy_goal_source":"g2"}' \
  --run-name rule-tune-100 2>&1 | tee planning_eval/rule-tune-100.out
```
- Each variant writes `planning_eval/rule-tune-100/policy.<tag>/`.
- What to look at:
  - max / final / success, and `Rule subgoaler events` in `result.txt`;
  - stalls: blocks with `rule.events` containing `stall` in `blocks/`;
  - `failure_table` recovery;
  - the videos.
- Thresholds are in `rules.Bands`.
- There is no every-80 baseline on train scenes (no goals.npz there), so R2 compares rule variants only.

```bash
# R3  rule oracle on the val benchmark (900 episodes, ~65-70 min): the ceiling for the subgoal network
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --scenes 300 --sample-seeds 0 2 3 --block-log --videos 19 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --run-name rule-oracle-900 2>&1 | tee planning_eval/rule-oracle-900.out
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900 rule-oracle-900
$PY -m assignment.training.planning.compare gfwd-pgoal-cond-900-repro rule-oracle-900
```
- Use the R2 winner's config.
- The ceiling is worth collecting with only if it clearly beats N2/N2r (≈ 3.04 merged).

```bash
# C0  DAgger round 0: rule-driven p-goal on train-split scenes from 230000, 2 sample seeds
#     batch a: 1,500 scenes x 2 = 3,000 episodes (seeds 230000-231880), ~3.6 h
$PY -m assignment.training.planning.evaluate checkpoints/policy/p-goal/policy.pt \
  --world-model checkpoints/stack-baseline/smwm-c3.pt --kind rule \
  --split train --start-seed 230000 --scenes 1500 --sample-seeds 0 1 --videos 4 \
  --configs '{"candidates":16,"generate":16,"execute":1,"policy_goal":true}' \
  --save-latents dataset/subgoal/c0-a --run-name rule-c0-a 2>&1 | tee planning_eval/rule-c0-a.out
$PY -m assignment.training.subgoal.pack dataset/subgoal/c0-a --out dataset/subgoal/c0
```
- Batch a is about 0.4 MB per episode, so about 1.2 GB.
- Later batches:
  - b: `--start-seed 231881 --scenes 1500` → `dataset/subgoal/c0-b`, `--run-name rule-c0-b`, ~3.6 h;
  - c: `--start-seed 233788 --scenes 2000` → `c0-c`, ~4.8 h.
  - Re-pack with every folder: `pack dataset/subgoal/c0-a dataset/subgoal/c0-b ... --out dataset/subgoal/c0`.
- Use the R2/R3 config.
- An interrupted batch keeps its finished part files. `pack` reads them even without manifest lines.

Stage 4 (2026-12-07): `train_subgoal.py` trains the g1-only network (`subgoal_net.py`, schema
`subgoal-net-v2`). It takes the current and C−1 previous latents and regresses the rule's next subgoal
latent g1 with a plain L2 loss. It has no g2 head, no dropout and no loss weights, and uses a fixed optimizer.
`--context --width --depth --steps --batch --lr --fraction` are the only knobs, and `best.pt` has the lowest val
loss. That is the R2d configuration (`min` scoring, policy goal g1), where g2 is never used. Evaluate the network
with `--kind subgoal --subgoal-net checkpoints/subgoal/<run>/best.pt --rule-labels`. The online subgoal error
then appears in `result.txt` as "Driving subgoal vs rule g1". Commands: MEMO.md §5 "Two parallel lines".

## Smoke tests (2026-12-05, Claude)

- **Unit tests.** `python -m unittest tests.test_rules` passes (11 tests, including profile equality for all
  18 edge × height × material specs). `tests.test_goal_policy`, `tests.test_subgoal_net` and the
  `test_keyframes` functions also pass.
- **Postures.** On 2 episodes: 32 (spec, type) entries. The full calibration takes 0.4 s (1,464 episodes,
  144 entries). Calibrated pre_close box offsets differ from the profile formula by ~5 mm in z.
- **Identity test** on the first 3 nominal gen-val episodes, with the 2-episode postures:
  - agreement 0.981;
  - S1 g1 vs kf_z median 0.001, p90 0.009;
  - S1 g2 median 0.002, p90 0.025;
  - references: current frame median 0.361, p90 1.70; natural jitter median 0.004, p90 0.046;
  - gate PASS.
- **Type-only check** on all 36 nominal gen-val episodes: agreement 0.976 (8,214 blocks). Residual misses
  sit 1–2 blocks before a phase boundary: the end of release (pre_retreat → pre_return) and the end of
  retreat (pre_return → pre_descend).
- **Gate 0** (`--gate0 --limit 2`): 448 blocks, max pixel difference 0.
- **`--kind rule`**, 2 train scenes × 400 steps:
  - vec (18 s) and proc (8 s) both run;
  - the first box is placed by step ~255 and the second grasp is under way by step 400;
  - the video SUBGOAL row shows the synthesized g1.
- **Bit identity.** goal-fwd with and without `--rule-labels` under `--msaa 2` (2 val scenes × 400 steps):
  0 of 160 blocks differ in any shared field, and the episode records are identical.
- **Latents.** `--save-latents` on 2 episodes (scene 230000, sample seeds 0 and 1) + `pack`: 160 rows, all
  arrays present, `index.json` correct.
- **`--kind subgoal --rule-labels`** with an untrained network (it predicts the current latent): runs,
  logs `rule_d1`, and sets flags bit2.
