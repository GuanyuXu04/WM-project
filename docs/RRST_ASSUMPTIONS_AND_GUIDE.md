# Recursive Residual Subgoal Transport (`rrst-fwd`): Architecture, Assumptions & CLI Guide

## 1. Motivation & Summary

Empirical analysis of `e9` (`goal-fwd`, 900 episodes: `1.910 ± 0.037` / `1.944 ± 0.037`) and `e11` (`act`, 900 episodes: `1.898 ± 0.038` / `1.974 ± 0.037`) shows that modifying the local action-scoring geometry around **static** scripted subgoals yields no statistically significant gain. Once the live scene state diverges structurally from the scripted trajectory $G^{(0)}$, static future subgoals become invalid targets:

1. **Off-center partial towers**: Lower boxes placed slightly off-center leave future `carry_end` subgoals pointing to the nominal green-zone center rather than the actual tower top, causing edge-levering drops and collapses (`24%–26%` of episodes have `max_placed > final_count`).
2. **Object-order permutations**: Grasping box $B$ when $G^{(0)}$ expected box $A$ leaves future subgoals trying to grasp $B$ from an empty spot while ignoring $A$ (and misestimating tower height when 55 mm and 85 mm boxes swap).
3. **Grasp slips & mid-transport drops**: Displaced boxes move to new table poses while `pre_grasp` stays fixed at the initial pose; worse, monotonic `goal_index` advancement traps `48.2%–58.3%` of failed episodes on `HOLD` carry subgoals with an empty hand.

`rrst-fwd` keeps the clean `forward` (`fwd`) world-model scorer (discarding `act`) and updates the subgoal latent sequence $G^{(t)}$ **online and recursively after every executed action block** via `RRSTUpdater` ($\text{GRU}_\theta + \Delta_\theta$), paired with bidirectional phase synchronization and an optional `LatentRGBDecoder` ($D_\psi$) for visualizing updated subgoals in videos.

---

## 2. Documented Assumptions, Verification & Refinements

| # | Initial Assumption | Empirical Verification | Refinement Implemented |
|---|---|---|---|
| **A1** | Resampling every scene's subgoals into fixed $4 \times 4 = 16$ canonical slots is sufficient. | Inspected all 300 scenes in `dataset/goals/scripted-val300-every80/goals.npz`: `sub_count` varies in `[18, 22]` because `--every 80` matches **1 exact policy horizon** ($16 \times 5 = 80$ env steps), and some scenes (e.g. `100035`) already hold box 0 at `subgoal[0]`. Deleting/resampling frames distorts inter-subgoal `gap` and nominal horizon reachability. | Kept variable-length $M$ `every=80` tokens directly in Transformer $\Delta_\theta$, annotating each token $j$ via `decompose_subgoals()` with `(stage_id, role_id, rel_pos)`. When $\Delta_\theta = \mathbf{0}$, $G^{(t)} \equiv G^{(0)}$ bit-for-bit. |
| **A2** | Frozen `HoldingProbe` and `CountProbe` accurately recover subgoal structure and live tower count without privileged state. | Checked `holding-mlp-c1.pt` and `count5-mlp-c1.pt` against privileged `goal-labels.npz` on `val300`: ~99% agreement; 296/300 scenes have 4 clean held stretches (`count_probe` disambiguates the other 4). However, during `HOLD` carry over the tower, hand occlusion causes transient `count_probe` jitter between $k$ and $k+1$. | `rrst-fwd` updates `k_tower` strictly on **unheld (`H == False`) frames** smoothed over 3 blocks (requiring hands-free `C == False` or $\ge 2$ unheld frames), preventing mid-air occlusion from corrupting tower count. |
| **A3** | Latent subgoal updates might reduce to linear addition/subtraction $g_j + (z_t - \hat{g}_t)$. | In `StackJEPA` (`ViT-Tiny` CLS + nonlinear MLP projector), $z_t - \hat{g}_t$ after placing box 2 off-center encodes only the tower shift (hand is retracted), **not** shifting the hand+box 3 in future `carry_end`; similarly, A/B swaps and 55 mm/85 mm height changes are nonlinear manifold jumps. | Implemented `RRSTUpdater`: `GRU_\theta` aggregates episode history into $r_t$, and a 3-layer Transformer $\Delta_\theta$ uses **self-attention across all $M$ subgoals** (for cross-stage swap propagation) and **cross-attention to `[z_0, z_t, r_t, residuals]`**. |
| **A4** | Raw state-to-subgoal difference $z_t - g_m$ measures failure residual. | Mid-transition between $g_{m-1}$ and $g_m$, $z_t - g_m$ is dominated by normal unfinished tangential progress; feeding it directly as residual risks goal collapse toward $z_t$. | Stripped tangential progress via orthogonal segment projection $e_t^{\text{plan}} = z_t - \Pi_{[g_{m-1}^{(t-1)}, g_m^{(t-1)}]}(z_t)$, paired with 1-step world-model surprise $e_t^{\text{dyn}} = z_t - \hat{z}_{t|t-1}^{\text{WM}}$. Reused `_choose`'s rollout tensor (`_pred_queue`) so $e_t^{\text{dyn}}$ costs **zero extra world-model calls** and triggers **zero CUDA-graph recompilations** in `--engine vec`. |
| **A5** | Recursive step-by-step updates $G^{(t)} = f(G^{(t-1)}, z_t)$ stay on the JEPA latent manifold over 359 plan steps. | Unanchored autoregressive updates over hundreds of steps can accumulate bias or collapse consecutive subgoals (`gap -> 0`). | Anchored transport on $G^{(0)}$ ($G^{(t)} = G^{(0)} + \gamma_t \Delta_\theta(G^{(0)}, G^{(t-1)}, \dots)$) with zero-initialized output head, vanish-at-zero envelope $\gamma_t$, frozen completed stages ($s_j < k_{\text{tower}}$), `gap` floored at `0.25 * median(gap_nom)`, and an explicit **fixed-point consistency loss** $\mathcal{L}_{\text{fp}}$ during $K$-step unrolled training. |
| **A6** | `ScriptedStackPolicy(recovery=True)` can directly generate counterfactual ground-truth subgoals from arbitrary perturbed states. | Tested resuming `ScriptedStackPolicy` mid-episode: (1) starting in `clear` while a box is held in mid-air opens fingers and drops the box; (2) `env.score(window=21)` misses freshly placed towers; (3) EGL hangs on hybrid-GPU Linux without `MUJOCO_EGL_DEVICE_ID`. | Implemented `make_counterfactual_oracle()` using instantaneous `signals.tower()`, closed-finger mid-air continuation (`lift`/`transport`), upright-first ordering, live bounding-box clearance adaptation, snapshot-only rendering, and worker `MUJOCO_EGL_DEVICE_ID` binding. Enforced `--split train` (blocking `val` without `--allow-val`) for zero benchmark leakage. |
| **A7** | Standard `goal_index` advancement suffices once $G^{(t)}$ is updated. | Even with updated `pre_grasp` latents, monotonic `self.index` cannot move backward if a box slips/drops after `catch_up` into a `HOLD` subgoal or if a tower partially collapses. | Added debounced bidirectional synchronization (`rrst_regress` / `rrst_sync`) in `_rrst_step()`: empty-hand `HOLD` stalls ($\ge 4$ blocks without `k_tower` gain) and tower collapses ($\ge 6$ hands-free blocks with `k_tower < stage_id[m]`) regress `self.index` to `stage_entry[k_tower]`. |
| **A8** | Uniform pixel L1 loss suffices to train `LatentRGBDecoder` ($D_\psi$). | In `128x256` frames, ~80% of pixels are static dark background/table; uniform L1 blurs small colored boxes and thin white fingers. | Weighted L1 + MSE by `1 + 3*(chroma > 0.12) + 2*(luma > 0.45) + 3*edge_mag` plus a `0.35` spatial-gradient L1 term, sharpening boxes, tower alignment, and hand fingers. |

### Smoke-Test Verification Summary
Verified end-to-end on branch `rrst` across all stages (`rrst_data` -> `rrst_decoder` -> `rrst_train` -> `evaluate` on both `--engine vec` and `--engine proc`):
- **Counterfactual Oracle Recovery**: Verified live MuJoCo branch recovery across `swapped` (`6/6` 4-box completion), `slip_drop` (`5/6` settled / `6/6` 4-box touch), `offset` (`4/5` on standing partial towers), `compound`, and `onpolicy_df`.
- **`RRSTUpdater` ($\text{GRU}_\theta + \Delta_\theta$)**: Even in a 300-step 5-scene smoke run evaluated on a scene-disjoint holdout scene, `RRSTUpdater` reduced counterfactual subgoal MSE by **`19.53%`** overall (`44.63%` on `pre_grasp`, `22.53%` on `carry_start`, `14.54%` on `carry_end`), improved `within_tau` hit rate (`0.574 -> 0.617`, `pre_grasp`: `0.348 -> 0.652`), showed a **`+7.8%`** ablation gain from `GRU_\theta` recurrent memory over `no_gru`, preserved nominal subgoals (`within_tau = 1.0`), and achieved **`6e-5` gaps** 5-step fixed-point drift.
- **Closed-Loop `rrst-fwd` (`vec` + `proc` + Live Decoded Video)**: Verified CUDA-graphed batched `vec` evaluation, `proc` evaluation, live `LatentRGBDecoder` bottom-panel video rendering (`m=... RRST HOLD/FREE ... dG=...`), and closed-loop `rrst_regress` recovery immediately after a live MuJoCo `grasp_failure` event (`scene_100038`: regressed `m: 1 -> 0` after 4 empty-handed blocks instead of stalling on `HOLD`).

---

## 3. End-to-End CLI Commands

Run all commands from the repository root using the `cis6280` Python environment (e.g. `conda activate cis6280`).

### Step 1: Collect Counterfactual RRST & Decoder Dataset (Train Split Only, Zero Val Leakage)
```bash
python -m assignment.training.planning.rrst_data \
    --out dataset/rrst/train-cf \
    --world-model checkpoints/stack-baseline/smwm-c3.pt \
    --policy checkpoints/stack-baseline/df-smwm-c1-sigma04.pt \
    --scenes 400 \
    --split train \
    --modes offset swapped slip_drop compound \
    --anchors-per-rollout 3 \
    --onpolicy-frac 0.25 \
    --workers 12 \
    --gpus 0 \
    --resume
```
Simulation workers never import torch; each spools a rollout's frames to `<out>/_spool/` as soon as it is
simulated, and the main process (the only CUDA context) encodes them, writes `episodes/` + `decoder/` and then the
completion marker `scenes/s{seed}.json`. `--resume` skips completed scenes (re-running the identical command
continues after a crash; a larger `--scenes` extends a finished dataset). New scenes are held back while system
`MemAvailable` < `--min-free-gb` (4). `manifest.json`, `decoder_frames.u8` and `decoder_latents.npz` are assembled at
the end, or at any time from the scenes completed so far with `--finalize-only`.

### Step 2: Train & Evaluate the Latent-to-RGB Decoder ($D_\psi$)
```bash
# Train decoder
python -m assignment.training.planning.rrst_decoder \
    --data dataset/rrst/train-cf \
    --out checkpoints/rrst/decoder \
    --steps 8000 \
    --batch 64 \
    --eval-every 1000

# Standalone evaluation (writes eval_metrics.json & eval_recon_preview.png)
python -m assignment.training.planning.rrst_decoder \
    --data dataset/rrst/train-cf \
    --out checkpoints/rrst/decoder \
    --eval-only \
    --checkpoint checkpoints/rrst/decoder/model.pt
```

### Step 3: Train & Evaluate `RRSTUpdater` ($\text{GRU}_\theta + \Delta_\theta$)
```bash
# Train GRU_theta + Delta_theta with 4-step closed-loop recursive unroll
python -m assignment.training.planning.rrst_train \
    --data dataset/rrst/train-cf \
    --out checkpoints/rrst/updater \
    --decoder checkpoints/rrst/decoder/model.pt \
    --steps 12000 \
    --batch 64 \
    --unroll-k 4 \
    --eval-every 1000

# Standalone evaluation (reports per-mode/per-role MSE reduction, tau hit-rate, GRU ablation,
# 5-step fixed-point drift, and writes eval_subgoal_sheet.png via decoder)
python -m assignment.training.planning.rrst_train \
    --data dataset/rrst/train-cf \
    --out checkpoints/rrst/updater \
    --eval-only \
    --checkpoint checkpoints/rrst/updater/model.pt \
    --decoder checkpoints/rrst/decoder/model.pt
```

### Step 4: Full 900-Episode Closed-Loop Evaluation of `rrst-fwd` (Matching `e9` / `e11` Protocol)
```bash
python -m assignment.training.planning.evaluate \
    --run-name e12-rrst-fwd-c16-300 \
    --kind rrst-fwd \
    --checkpoint checkpoints/stack-baseline/df-smwm-c1-sigma04.pt \
    --world-model checkpoints/stack-baseline/smwm-c3.pt \
    --goals dataset/goals/scripted-val300-every80/goals.npz \
    --rrst-updater checkpoints/rrst/updater/model.pt \
    --rrst-decoder checkpoints/rrst/decoder/model.pt \
    --candidates 16 \
    --execute 1 \
    --n-steps 10 \
    --tau 0.25 \
    --episodes 300 \
    --start-seed 100000 \
    --split val \
    --seed 0 2 3 \
    --videos 20 \
    --engine vec \
    --envs 16 \
    --gpus 0
```

To statistically compare `e12-rrst-fwd-c16-300` against `e9-goal-fwd-c16-300`:
```bash
python -m assignment.training.planning.compare \
    planning_eval/e9-goal-fwd-c16-300 \
    planning_eval/e12-rrst-fwd-c16-300
```
