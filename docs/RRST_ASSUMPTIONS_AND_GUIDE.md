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
| **A6** | `ScriptedStackPolicy(recovery=True)` can directly generate counterfactual ground-truth subgoals from arbitrary perturbed states. | Tested resuming `ScriptedStackPolicy` mid-episode: (1) starting in `clear` while a box is held in mid-air opens fingers and drops the box; (2) `env.score(window=21)` misses freshly placed towers; (3) EGL hangs on hybrid-GPU Linux without `MUJOCO_EGL_DEVICE_ID`. | Implemented `make_counterfactual_oracle()` using instantaneous `signals.tower()`, closed-finger mid-air continuation (`lift`/`transport`), upright-first ordering, live bounding-box clearance adaptation (tipped boxes only), and GPU-free simulation workers whose spooled MuJoCo states are rendered by the main process (see A9 for the label alignment). Enforced `--split train` (blocking `val` without `--allow-val`) for zero benchmark leakage. |
| **A7** | Standard `goal_index` advancement suffices once $G^{(t)}$ is updated. | Even with updated `pre_grasp` latents, monotonic `self.index` cannot move backward if a box slips/drops after `catch_up` into a `HOLD` subgoal or if a tower partially collapses. | Added debounced bidirectional synchronization (`rrst_regress` / `rrst_sync`) in `_rrst_step()`: empty-hand `HOLD` stalls ($\ge 4$ blocks without `k_tower` gain) and tower collapses ($\ge 6$ hands-free blocks with `k_tower < stage_id[m]`) regress `self.index` to `stage_entry[k_tower]`. |
| **A9** | Hand-written frame rules (pre-grasp at `h0-15`, carry over `[lift, lower]`, post-place over `[h1+12, end]`) align oracle frames with the every-80 nominal subgoals. | Identity test (oracle branched from **unperturbed** nominal states, every 40 steps): the v1 labels sat at $\lvert G^*-G^{(0)}\rvert = 0.52$ median nominal gaps, the same as every perturbation mode (0.53–0.59). So the targets measured the oracle/nominal mismatch, not the perturbation, and contradicted the $\Delta=0$ nominal anchors. The oracle also restarted in-progress actions (it re-grasped a just-released box that `structure()` does not yet count, reopened closing fingers, and climbed back out of a descent). | v2 labels: (1) piecewise-linear time warping between the controller's own phase boundaries (`_phase_timeline` / `_warp_slots`); the last subgoal maps to the moment the 4th box is counted; (2) the oracle resumes the in-progress phase (close / descend / lower / release, with age inferred from finger closure and wrist height); (3) frozen subgoals (`stage_id < k_start`) are not labelled. Identity test on 6 scenes / 211 anchors: mean 0.009–0.037 gaps, m* and masks 100% exact. True per-mode shifts are now visible: offset 0.10, swapped 0.22, slip_drop 0.07, compound 0.10, on-policy 0.08. |
| **A10** | Hand-picked perturbation ranges (offsets 12–28 mm, drops released 4–14 cm from the goal, prefixes of 550–1050 steps) cover the states RRST meets at test time. | Test time (e9 goal-fwd, 900 episodes): 1.1 grasp failures, 0.66 drops and 0.18 collapses per episode, concentrated at k=1–2 (drops are 12/33/58/35% of lifts at k=0/1/2/3). Closed-loop DF rollouts (40 train scenes) place boxes on a 1-box tower p50 34 / p90 49 mm off-centre and lose 0.26 boxes per lift, landing p25 45 / p50 185 / p90 360 mm from the tower. The collector instead put offset anchors 100% at k=1, had no k=3 anchors at all (stage 3 starts near step 1100), tried anchors in time order (so they clustered early), and on-policy anchors were all k=0. G0 was already within the planner's 0.5-gap threshold of 93% of the v2 targets. | Perturbations p2: the event's tower height is drawn from `EVENT_STAGE_P` = [0.2, 0.3, 0.3, 0.2]. Offsets go on a random subset of boxes at 4–38 mm (20% near-identity); drops release 5–40 mm (35%) or 40–300 mm (65%) from the target; a new knock event carries the box below the tower top, so it collapses. Prefixes run to the full horizon. Anchors are taken after the event, round-robin over k. On-policy rollouts run 300 blocks with anchors after real failures. Pilot on the same 24 scenes, at the same cost (7.0 vs 6.9 min with 12 workers): perturbed anchors move from k=0/1/2/3 = 76/192/11/0 to 39/75/88/68, and anchors with a target beyond 0.5 gaps rise from 6→23% (offset), 9→25% (compound) and 39→79% (on-policy); 12–38% stay near-identity. |
| **A8** | Uniform pixel L1 loss suffices to train `LatentRGBDecoder` ($D_\psi$). | In `128x256` frames, ~80% of pixels are static dark background/table; uniform L1 blurs small colored boxes and thin white fingers. | Weighted L1 + MSE by `1 + 3*(chroma > 0.12) + 2*(luma > 0.45) + 3*edge_mag` plus a `0.35` spatial-gradient L1 term, sharpening boxes, tower alignment, and hand fingers. |

### Smoke-Test Verification Summary
> The `RRSTUpdater` numbers below were measured on **v1** labels (0.52-gap noise floor, see A9) and must be
> re-measured on a v2 dataset (`schema: rrst-counterfactual-v2`).

Verified end-to-end on branch `rrst` across all stages (`rrst_data` -> `rrst_decoder` -> `rrst_train` -> `evaluate` on both `--engine vec` and `--engine proc`):
- **Counterfactual Oracle Recovery**: Verified live MuJoCo branch recovery across `swapped` (`6/6` 4-box completion), `slip_drop` (`5/6` settled / `6/6` 4-box touch), `offset` (`4/5` on standing partial towers), `compound`, and `onpolicy_df`.
- **`RRSTUpdater` ($\text{GRU}_\theta + \Delta_\theta$)**: Even in a 300-step 5-scene smoke run evaluated on a scene-disjoint holdout scene, `RRSTUpdater` reduced counterfactual subgoal MSE by **`19.53%`** overall (`44.63%` on `pre_grasp`, `22.53%` on `carry_start`, `14.54%` on `carry_end`), improved `within_tau` hit rate (`0.574 -> 0.617`, `pre_grasp`: `0.348 -> 0.652`), showed a **`+7.8%`** ablation gain from `GRU_\theta` recurrent memory over `no_gru`, preserved nominal subgoals (`within_tau = 1.0`), and achieved **`6e-5` gaps** 5-step fixed-point drift.
- **Closed-Loop `rrst-fwd` (`vec` + `proc` + Live Decoded Video)**: Verified CUDA-graphed batched `vec` evaluation, `proc` evaluation, live `LatentRGBDecoder` bottom-panel video rendering (`m=... RRST HOLD/FREE ... dG=...`), and closed-loop `rrst_regress` recovery immediately after a live MuJoCo `grasp_failure` event (`scene_100038`: regressed `m: 1 -> 0` after 4 empty-handed blocks instead of stalling on `HOLD`).

---

## 3. End-to-End CLI Commands

Run all commands from the repository root using the `cis6280` Python environment (e.g. `conda activate cis6280`).

### Step 1: Collect Counterfactual RRST & Decoder Dataset (Train Split Only, Zero Val Leakage)
```bash
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
  nohup python -m assignment.training.planning.rrst_data \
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
    --resume > dataset/rrst/train-cf.log 2>&1 &
```
`systemd-run ... MemoryMax` confines an out-of-memory kill to this job (never the desktop), and `nohup` keeps the
job alive when the terminal is closed; re-run the same command to continue.

Simulation workers are physics only: no torch, and no GL at all (`MUJOCO_GL=disable` in worker processes, so an
accidental render raises). Each worker reuses one env per scene and spools every rollout's MuJoCo **states**
(~3 MB per scene) to `<out>/_spool/s{seed}/`, writing `meta.pkl` last. The main process (the only GL and CUDA
context) renders the states, which matches live rendering to 0.004% of pixels (max one 8-bit level); encodes them; and writes `episodes/` +
`decoder/`, fsync'ed, then the completion marker `scenes/s{seed}.json`, and only then deletes the spool.

Do not run many EGL processes on a GPU that drives a display. On the Legion laptop the external monitor on
the NVIDIA card went black under 12 EGL workers, and once the GPU's GSP firmware crashed (`journalctl -k | grep NVRM`).

`--resume` skips completed scenes and drops markers whose files are missing or empty. It encodes finished
simulations still in the spool instead of re-simulating them; partial ones are re-simulated (deterministic per
seed). Re-running the identical command continues after a crash, and a larger `--scenes` extends a finished
dataset. Datasets made with another label scheme or perturbation version (`schema`, `perturbations` in `collect_config.json`) are refused. New scenes are held back while system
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
