"""Train and evaluate RRSTUpdater (GRU_theta + Delta_theta) on counterfactual subgoal data.

Supports both full training (with periodic validation + EMA checkpointing) and standalone
evaluation (--eval-only) reporting:
  * Overall normalized latent MSE & relative error reduction vs static G^(0)
  * Gap-normalized subgoal accuracy (fraction within tau=0.25 of true oracle subgoals G*)
  * Breakdown by failure mode (nominal, offset, swapped, slip_drop, compound, onpolicy_df)
  * Breakdown by subgoal semantic role (pre_grasp, carry_start, carry_mid, carry_end, post_place)
  * Ablation of GRU_theta recurrent memory (full RRST vs zeroed r_t)
  * Multi-step closed-loop fixed-point stability check
  * Optional decoded visual comparison sheet when --decoder is provided

Usage (Train):
    python -m assignment.training.planning.rrst_train \\
        --data dataset/rrst/train-cf --out checkpoints/rrst/updater --steps 12000

Usage (Standalone Eval):
    python -m assignment.training.planning.rrst_train \\
        --data dataset/rrst/train-cf --out checkpoints/rrst/updater \\
        --eval-only --checkpoint checkpoints/rrst/updater/model.pt \\
        --decoder checkpoints/rrst/decoder/model.pt
"""
import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from assignment.training.planning.rrst_model import (
    ROLE_CARRY_END, ROLE_CARRY_MID, ROLE_CARRY_START, ROLE_POST_PLACE, ROLE_PRE_GRASP,
    RRSTConfig, RRSTUpdater, active_segment_residual, load_rrst_decoder, load_rrst_updater,
    manifold_nominal_residual, save_rrst_updater,
)

ROLE_NAMES = {
    ROLE_PRE_GRASP: 'pre_grasp',
    ROLE_CARRY_START: 'carry_start',
    ROLE_CARRY_MID: 'carry_mid',
    ROLE_CARRY_END: 'carry_end',
    ROLE_POST_PLACE: 'post_place',
}


class RRSTDataset:
    """In-memory padded episode & anchor tensors for fast GPU sequence + recursive unroll training.

    The large per-step / per-anchor tensors (z_seq, e_dyn_seq, e_nom_seq, probe_seq, g_nom, anchor targets)
    are stored in `storage_dtype` (float16 by default: the dataset files already hold z_seq, g_nom and the
    targets in float16, so only the two residuals are rounded) and get_anchors() returns float32 batches.
    This halves GPU and host memory (about 7.8 -> 3.9 GB of GPU memory for ~1700 training scenes)."""

    def __init__(self, data_dir: Path, subset: str, device='cuda', storage_dtype=torch.float16):
        self.data_dir = Path(data_dir)
        self.subset = subset
        self.device = torch.device(device)
        self.storage_dtype = storage_dtype
        np_store = np.float16 if storage_dtype == torch.float16 else np.float32

        manifest = json.loads((self.data_dir / 'manifest.json').read_text())
        self.z_mean = np.asarray(manifest['z_mean'], np.float32)
        self.z_std = np.asarray(manifest['z_std'], np.float32)
        recs = [r for r in manifest['episodes'] if r['subset'] == subset]
        if not recs:
            # Fallback if dataset is tiny (e.g. smoke test with all train)
            recs = manifest['episodes']

        raw_eps = []
        for r in recs:
            with np.load(self.data_dir / r['file'], allow_pickle=False) as f:
                raw_eps.append({k: f[k] for k in f.files})

        n_ep = len(raw_eps)
        t_max = max(len(e['z_seq']) for e in raw_eps)
        m_max = max(len(e['g_nom']) for e in raw_eps)
        d = raw_eps[0]['z_init'].shape[-1]
        p_dim = raw_eps[0]['probe_seq'].shape[-1]

        z_init = np.zeros((n_ep, d), np.float32)
        g_nom = np.zeros((n_ep, m_max, d), np_store)
        goal_mask = np.zeros((n_ep, m_max), bool)
        stage_id = np.zeros((n_ep, m_max), np.int64)
        role_id = np.zeros((n_ep, m_max), np.int64)
        rel_pos = np.zeros((n_ep, m_max), np.float32)
        gap_nom = np.ones((n_ep, m_max), np.float32)

        z_seq = np.zeros((n_ep, t_max, d), np_store)
        e_dyn_seq = np.zeros((n_ep, t_max, d), np_store)
        probe_seq = np.zeros((n_ep, t_max, p_dim), np_store)
        ep_modes = []

        anc_ep, anc_block, anc_m_star, anc_k_start = [], [], [], []
        anc_mask_list, anc_target_list, anc_modes, anc_tags = [], [], [], []

        for i, e in enumerate(raw_eps):
            m_i = len(e['g_nom'])
            t_i = len(e['z_seq'])
            zi = e['z_init'].astype(np.float32)
            gn = e['g_nom'].astype(np.float32)
            z_init[i] = zi
            g_nom[i, :m_i] = gn
            goal_mask[i, :m_i] = True
            stage_id[i, :m_i] = e['stage_id']
            role_id[i, :m_i] = e['role_id']
            rel_pos[i, :m_i] = e['rel_pos'].astype(np.float32)

            prev = np.concatenate([zi[None], gn[:-1]], axis=0)
            gp = np.sum(np.square(gn - prev), axis=-1)
            med_gp = max(float(np.median(gp)), 1e-6)
            gap_nom[i, :m_i] = np.maximum(gp, 0.25 * med_gp)

            zs = e['z_seq'].astype(np.float32)
            zwm = e['z_wm_pred'].astype(np.float32)
            z_seq[i, :t_i] = zs
            e_dyn_seq[i, 1:t_i] = zs[1:t_i] - zwm[1:t_i]
            probe_seq[i, :t_i] = e['probe_seq'].astype(np.float32)
            mode_str = str(e['mode'])
            ep_modes.append(mode_str)

            for a_idx in range(len(e['anc_block'])):
                b_step = int(e['anc_block'][a_idx])
                if b_step >= t_i:
                    continue
                mask_pad = np.zeros(m_max, bool)
                mask_pad[:m_i] = e['anc_mask'][a_idx]
                if not mask_pad.any():
                    continue
                targ_pad = np.zeros((m_max, d), np_store)
                targ_pad[:m_i] = e['anc_g_target'][a_idx]

                anc_ep.append(i)
                anc_block.append(b_step)
                anc_m_star.append(int(e['anc_m_star'][a_idx]))
                anc_k_start.append(int(e['anc_k_start'][a_idx]))
                anc_mask_list.append(mask_pad)
                anc_target_list.append(targ_pad)
                anc_modes.append(mode_str)
                anc_tags.append(str(e['anc_tags'][a_idx]))

        self.z_init = torch.from_numpy(z_init).to(self.device)
        self.g_nom = torch.from_numpy(g_nom).to(self.device)
        self.goal_mask = torch.from_numpy(goal_mask).to(self.device)
        self.stage_id = torch.from_numpy(stage_id).to(self.device)
        self.role_id = torch.from_numpy(role_id).to(self.device)
        self.rel_pos = torch.from_numpy(rel_pos).to(self.device)
        self.gap_nom = torch.from_numpy(gap_nom).to(self.device)

        self.z_seq = torch.from_numpy(z_seq).to(self.device)
        self.e_dyn_seq = torch.from_numpy(e_dyn_seq).to(self.device)
        self.probe_seq = torch.from_numpy(probe_seq).to(self.device)

        # Precompute manifold nominal residual e_nom_seq on GPU in chunks (float32 math, stored like z_seq)
        e_nom_chunks = []
        with torch.no_grad():
            for s0 in range(0, n_ep, 32):
                s1 = min(n_ep, s0 + 32)
                en = manifold_nominal_residual(
                    self.z_seq[s0:s1].float(), self.z_init[s0:s1], self.g_nom[s0:s1].float(), self.goal_mask[s0:s1]
                )
                e_nom_chunks.append(en.to(storage_dtype))
        self.e_nom_seq = torch.cat(e_nom_chunks, dim=0)
        self.e_nom_seq[:, 0] = 0.0

        self.anc_ep = torch.tensor(anc_ep, dtype=torch.long, device=self.device)
        self.anc_block = torch.tensor(anc_block, dtype=torch.long, device=self.device)
        self.anc_m_star = torch.tensor(anc_m_star, dtype=torch.long, device=self.device)
        self.anc_k_start = torch.tensor(anc_k_start, dtype=torch.long, device=self.device)
        self.anc_mask = torch.from_numpy(np.stack(anc_mask_list)).to(self.device)
        self.anc_target = torch.from_numpy(np.stack(anc_target_list)).to(self.device)
        self.anc_modes = anc_modes
        self.anc_tags = anc_tags
        self.ep_modes = ep_modes

    def __len__(self):
        return len(self.anc_ep)

    def sample_batch(self, generator, batch_size):
        idx = torch.randint(0, len(self.anc_ep), (batch_size,), generator=generator, device=self.device)
        return self.get_anchors(idx)

    def get_anchors(self, idx):
        ep = self.anc_ep[idx]
        b_step = self.anc_block[idx]
        b_max = int(b_step.max().item()) + 1
        return dict(
            idx=idx,
            ep=ep,
            b_step=b_step,
            m_star=self.anc_m_star[idx],
            k_start=self.anc_k_start[idx],
            anc_mask=self.anc_mask[idx],
            g_target=self.anc_target[idx].float(),
            z_init=self.z_init[ep],
            g_nom=self.g_nom[ep].float(),
            goal_mask=self.goal_mask[ep],
            stage_id=self.stage_id[ep],
            role_id=self.role_id[ep],
            rel_pos=self.rel_pos[ep],
            gap_nom=self.gap_nom[ep],
            z_seq=self.z_seq[ep, :b_max].float(),
            e_nom_seq=self.e_nom_seq[ep, :b_max].float(),
            e_dyn_seq=self.e_dyn_seq[ep, :b_max].float(),
            probe_seq=self.probe_seq[ep, :b_max].float(),
        )


def unroll_predict(model: RRSTUpdater, batch: dict, unroll_k: int = 4, zero_gru: bool = False):
    """Run full-prefix GRU_theta from t=0..b_step, then K-step closed-loop recursive Delta_theta unroll."""
    r_seq, _ = model.forward_gru_sequence(
        batch['z_seq'], batch['z_init'], batch['e_nom_seq'], batch['e_dyn_seq'], batch['probe_seq']
    )
    if zero_gru:
        r_seq = torch.zeros_like(r_seq)

    bsz = len(batch['ep'])
    b_idx = torch.arange(bsz, device=batch['z_init'].device)
    b_step = batch['b_step']
    g_nom = batch['g_nom']
    g_cur = g_nom.clone()
    g_prev_step = g_nom.clone()
    freeze_mask = (batch['stage_id'] < batch['k_start'][:, None]).unsqueeze(-1)  # (B, M, 1)

    for offset in range(unroll_k - 1, -1, -1):
        t_cur = (b_step - offset).clamp(min=1)
        z_t = batch['z_seq'][b_idx, t_cur]
        r_t = r_seq[b_idx, t_cur]
        ed_t = batch['e_dyn_seq'][b_idx, t_cur]
        pr_t = batch['probe_seq'][b_idx, t_cur]
        e_plan = active_segment_residual(z_t, batch['z_init'], g_cur, batch['m_star'])

        g_prev_step = g_cur
        g_next, delta_raw, gate = model.transport_step(
            g_nom, g_cur, z_t, batch['z_init'], r_t, e_plan, ed_t, pr_t,
            batch['stage_id'], batch['role_id'], batch['rel_pos'], batch['m_star'], batch['goal_mask'],
        )
        g_cur = torch.where(freeze_mask, g_cur, g_next)

    return g_cur, g_prev_step, delta_raw, gate, r_seq[b_idx, b_step]


def compute_rrst_loss(model: RRSTUpdater, batch: dict, unroll_k: int = 4):
    """Combined counterfactual target regression + cosine direction + fixed-point + identity regularizer."""
    g_pred, g_prev, delta_raw, _, r_b = unroll_predict(model, batch, unroll_k=unroll_k)

    mask = batch['anc_mask'] & batch['goal_mask']  # (B, M)
    inv_std = 1.0 / model.z_std.clamp(min=1e-6)
    err_norm = (g_pred - batch['g_target']) * inv_std
    sq_err = err_norm.square().mean(dim=-1)  # (B, M)
    huber_err = F.smooth_l1_loss(g_pred * inv_std, batch['g_target'] * inv_std, beta=0.5, reduction='none').mean(-1)

    # Higher weight on immediate active slot and critical alignment waypoints (pre_grasp & carry_end)
    m_len = g_pred.size(1)
    j_grid = torch.arange(m_len, device=g_pred.device)[None, :]
    w_slot = torch.ones_like(sq_err)
    w_slot = torch.where(j_grid == batch['m_star'][:, None], w_slot * 2.0, w_slot)
    is_crit = (batch['role_id'] == ROLE_CARRY_END) | (batch['role_id'] == ROLE_PRE_GRASP)
    w_slot = torch.where(is_crit, w_slot * 1.5, w_slot)
    w_eff = w_slot * mask.to(sq_err.dtype)
    denom = w_eff.sum().clamp(min=1.0)

    loss_reg = ((0.5 * sq_err + 0.5 * huber_err) * w_eff).sum() / denom

    # Directional cosine alignment on slots with meaningful counterfactual shift
    true_shift = (batch['g_target'] - batch['g_nom']) * inv_std
    pred_shift = (g_pred - batch['g_nom']) * inv_std
    shift_mag = true_shift.norm(dim=-1)  # (B, M)
    sig_mask = mask & (shift_mag > 1.5)  # > ~0.11 rms per dim across sqrt(192)
    if sig_mask.any():
        cos = F.cosine_similarity(pred_shift[sig_mask], true_shift[sig_mask], dim=-1)
        loss_dir = (1.0 - cos).mean()
    else:
        loss_dir = torch.zeros((), device=g_pred.device)

    # Fixed-point contractive consistency: applying transport_step once more at step b stays stationary
    bsz = len(batch['ep'])
    b_idx = torch.arange(bsz, device=g_pred.device)
    b_step = batch['b_step']
    z_b = batch['z_seq'][b_idx, b_step]
    ed_b = batch['e_dyn_seq'][b_idx, b_step]
    pr_b = batch['probe_seq'][b_idx, b_step]
    e_plan_fp = active_segment_residual(z_b, batch['z_init'], g_pred.detach(), batch['m_star'])
    g_fp, _, _ = model.transport_step(
        batch['g_nom'], g_pred.detach(), z_b, batch['z_init'], r_b.detach(), e_plan_fp, ed_b, pr_b,
        batch['stage_id'], batch['role_id'], batch['rel_pos'], batch['m_star'], batch['goal_mask'],
    )
    freeze_mask = (batch['stage_id'] < batch['k_start'][:, None])
    fp_mask = mask & (~freeze_mask)
    loss_fp = (((g_fp - g_pred.detach()) * inv_std).square().mean(-1) * fp_mask.float()).sum() / fp_mask.float().sum().clamp(min=1.0)

    # Temporal smoothness on calm steps (low dynamics surprise)
    ed_rms = (ed_b * inv_std).square().mean(-1).sqrt()  # (B,)
    calm = (ed_rms < 0.35).float()[:, None] * fp_mask.float()
    loss_smooth = (((g_pred - g_prev.detach()) * inv_std).square().mean(-1) * calm).sum() / calm.sum().clamp(min=1.0)

    # Exact zero-residual identity check on synthetic on-manifold states
    z_clean = batch['g_nom'][b_idx, batch['m_star']]
    zero_vec = torch.zeros_like(z_clean)
    zero_r = torch.zeros_like(r_b)
    _, delta_zero, _ = model.transport_step(
        batch['g_nom'], batch['g_nom'], z_clean, batch['z_init'], zero_r, zero_vec, zero_vec, pr_b,
        batch['stage_id'], batch['role_id'], batch['rel_pos'], batch['m_star'], batch['goal_mask'],
    )
    loss_id = ((delta_zero * inv_std).square().mean(-1) * batch['goal_mask'].float()).mean()

    total = loss_reg + 0.15 * loss_dir + 0.20 * loss_fp + 0.05 * loss_smooth + 0.25 * loss_id
    return total, dict(
        loss=float(total.detach()),
        reg=float(loss_reg.detach()),
        dir=float(loss_dir.detach()),
        fp=float(loss_fp.detach()),
        smooth=float(loss_smooth.detach()),
        id=float(loss_id.detach()),
    )


@torch.no_grad()
def evaluate_rrst(model: RRSTUpdater, ds: RRSTDataset, tau: float = 0.25, batch_size: int = 128):
    """Comprehensive evaluation of GRU_theta + Delta_theta on dataset `ds`."""
    model.eval()
    inv_std = 1.0 / model.z_std.clamp(min=1e-6)

    nom_sq_all, rrst_sq_all, nogru_sq_all = [], [], []
    nom_gap_all, rrst_gap_all, nogru_gap_all = [], [], []
    fp_drift_all = []

    by_mode = defaultdict(lambda: dict(nom_mse=[], rrst_mse=[], nogru_mse=[], nom_hit=[], rrst_hit=[]))
    by_role = defaultdict(lambda: dict(nom_mse=[], rrst_mse=[], nom_hit=[], rrst_hit=[]))

    n_total = len(ds)
    for s0 in range(0, n_total, batch_size):
        idx = torch.arange(s0, min(n_total, s0 + batch_size), device=ds.device)
        batch = ds.get_anchors(idx)
        g_pred, _, _, _, r_b = unroll_predict(model, batch, unroll_k=4, zero_gru=False)
        g_nogru, _, _, _, _ = unroll_predict(model, batch, unroll_k=4, zero_gru=True)

        # Fixed-point 5-step extra iteration drift check
        g_iter = g_pred.clone()
        bsz = len(idx)
        b_idx = torch.arange(bsz, device=ds.device)
        b_step = batch['b_step']
        z_b = batch['z_seq'][b_idx, b_step]
        ed_b = batch['e_dyn_seq'][b_idx, b_step]
        pr_b = batch['probe_seq'][b_idx, b_step]
        freeze_mask = (batch['stage_id'] < batch['k_start'][:, None]).unsqueeze(-1)
        for _ in range(5):
            ep_i = active_segment_residual(z_b, batch['z_init'], g_iter, batch['m_star'])
            gn_i, _, _ = model.transport_step(
                batch['g_nom'], g_iter, z_b, batch['z_init'], r_b, ep_i, ed_b, pr_b,
                batch['stage_id'], batch['role_id'], batch['rel_pos'], batch['m_star'], batch['goal_mask'],
            )
            g_iter = torch.where(freeze_mask, g_iter, gn_i)

        mask = batch['anc_mask'] & batch['goal_mask']  # (B, M)
        nom_mse = ((batch['g_nom'] - batch['g_target']) * inv_std).square().mean(-1)
        rrst_mse = ((g_pred - batch['g_target']) * inv_std).square().mean(-1)
        nogru_mse = ((g_nogru - batch['g_target']) * inv_std).square().mean(-1)

        gap = batch['gap_nom'].clamp(min=1e-6)
        nom_r = (batch['g_nom'] - batch['g_target']).square().sum(-1) / gap
        rrst_r = (g_pred - batch['g_target']).square().sum(-1) / gap
        nogru_r = (g_nogru - batch['g_target']).square().sum(-1) / gap
        fp_r = (g_iter - g_pred).square().sum(-1) / gap

        for k_b in range(bsz):
            m_k = mask[k_b]
            if not m_k.any():
                continue
            mode = ds.anc_modes[int(idx[k_b].item())]
            nm_v = nom_mse[k_b, m_k].cpu().numpy()
            rr_v = rrst_mse[k_b, m_k].cpu().numpy()
            ng_v = nogru_mse[k_b, m_k].cpu().numpy()
            nr_v = nom_r[k_b, m_k].cpu().numpy()
            rrr_v = rrst_r[k_b, m_k].cpu().numpy()
            ngr_v = nogru_r[k_b, m_k].cpu().numpy()

            nom_sq_all.append(nm_v)
            rrst_sq_all.append(rr_v)
            nogru_sq_all.append(ng_v)
            nom_gap_all.append(nr_v)
            rrst_gap_all.append(rrr_v)
            nogru_gap_all.append(ngr_v)
            fp_drift_all.append(fp_r[k_b, m_k].cpu().numpy())

            bm = by_mode[mode]
            bm['nom_mse'].append(nm_v)
            bm['rrst_mse'].append(rr_v)
            bm['nogru_mse'].append(ng_v)
            bm['nom_hit'].append((nr_v < tau).astype(np.float32))
            bm['rrst_hit'].append((rrr_v < tau).astype(np.float32))

            roles_k = batch['role_id'][k_b, m_k].cpu().numpy()
            if mode != 'nominal':
                for r_code, r_name in ROLE_NAMES.items():
                    sel = roles_k == r_code
                    if sel.any():
                        br = by_role[r_name]
                        br['nom_mse'].append(nm_v[sel])
                        br['rrst_mse'].append(rr_v[sel])
                        br['nom_hit'].append((nr_v[sel] < tau).astype(np.float32))
                        br['rrst_hit'].append((rrr_v[sel] < tau).astype(np.float32))

    def _cat_mean(xs):
        return float(np.concatenate(xs).mean()) if xs else 0.0

    overall_nom = _cat_mean(nom_sq_all)
    overall_rrst = _cat_mean(rrst_sq_all)
    overall_nogru = _cat_mean(nogru_sq_all)
    rel_red = 1.0 - overall_rrst / max(overall_nom, 1e-8)

    mode_summary = {}
    for m_name, d_m in sorted(by_mode.items()):
        nm = _cat_mean(d_m['nom_mse'])
        rm = _cat_mean(d_m['rrst_mse'])
        ng = _cat_mean(d_m['nogru_mse'])
        mode_summary[m_name] = dict(
            nom_mse=round(nm, 4),
            rrst_mse=round(rm, 4),
            no_gru_mse=round(ng, 4),
            mse_reduction_pct=round(100.0 * (1.0 - rm / max(nm, 1e-8)), 2) if nm > 1e-5 else 0.0,
            nom_within_tau=round(_cat_mean(d_m['nom_hit']), 4),
            rrst_within_tau=round(_cat_mean(d_m['rrst_hit']), 4),
        )

    role_summary = {}
    for r_name, d_r in by_role.items():
        nm = _cat_mean(d_r['nom_mse'])
        rm = _cat_mean(d_r['rrst_mse'])
        role_summary[r_name] = dict(
            nom_mse=round(nm, 4),
            rrst_mse=round(rm, 4),
            mse_reduction_pct=round(100.0 * (1.0 - rm / max(nm, 1e-8)), 2) if nm > 1e-5 else 0.0,
            nom_within_tau=round(_cat_mean(d_r['nom_hit']), 4),
            rrst_within_tau=round(_cat_mean(d_r['rrst_hit']), 4),
        )

    return dict(
        anchors=n_total,
        nom_mse=round(overall_nom, 4),
        rrst_mse=round(overall_rrst, 4),
        no_gru_mse=round(overall_nogru, 4),
        mse_reduction_pct=round(100.0 * rel_red, 2),
        gru_gain_pct=round(100.0 * (1.0 - overall_rrst / max(overall_nogru, 1e-8)), 2),
        nom_within_tau=round(float((np.concatenate(nom_gap_all) < tau).mean()), 4),
        rrst_within_tau=round(float((np.concatenate(rrst_gap_all) < tau).mean()), 4),
        no_gru_within_tau=round(float((np.concatenate(nogru_gap_all) < tau).mean()), 4),
        fixed_point_5step_drift_in_gaps=round(_cat_mean(fp_drift_all), 5),
        by_mode=mode_summary,
        by_role_perturbed=role_summary,
    )


@torch.no_grad()
def save_decoded_comparison_sheet(path: Path, model: RRSTUpdater, decoder, ds: RRSTDataset, max_rows: int = 8):
    """Render visual sheet: [Decoded Current z_t | Original Subgoal D(g^(0)) | RRST D(g^(t)) | Oracle D(g*)]."""
    from PIL import Image, ImageDraw

    model.eval()
    decoder.eval()
    # Pick diverse perturbed anchors (offset, swapped, slip_drop, compound, onpolicy_df)
    picked = []
    seen_modes = Counter()
    for a_i, mode in enumerate(ds.anc_modes):
        if mode == 'nominal':
            continue
        if seen_modes[mode] < max(2, max_rows // 3):
            picked.append(a_i)
            seen_modes[mode] += 1
        if len(picked) >= max_rows:
            break
    if not picked:
        picked = list(range(min(max_rows, len(ds))))

    idx = torch.tensor(picked, dtype=torch.long, device=ds.device)
    batch = ds.get_anchors(idx)
    g_pred, _, _, _, _ = unroll_predict(model, batch, unroll_k=4)

    rows_img = []
    for k in range(len(picked)):
        b_step = int(batch['b_step'][k].item())
        z_t = batch['z_seq'][k, b_step]
        mask_k = (batch['anc_mask'][k] & batch['goal_mask'][k]).cpu().numpy()
        roles_k = batch['role_id'][k].cpu().numpy()
        # Prefer showing carry_end (for offset/swapped) or pre_grasp (for slip_drop)
        mode_k = ds.anc_modes[picked[k]]
        want_role = ROLE_PRE_GRASP if mode_k == 'slip_drop' else ROLE_CARRY_END
        cand_js = [j for j in np.flatnonzero(mask_k) if roles_k[j] == want_role]
        j_vis = int(cand_js[0]) if cand_js else int(np.flatnonzero(mask_k)[0])

        lat_quad = torch.stack([
            z_t,
            batch['g_nom'][k, j_vis],
            g_pred[k, j_vis],
            batch['g_target'][k, j_vis],
        ], dim=0)
        imgs = decoder.decode_uint8(lat_quad)  # (4, 128, 256, 3)
        titles = [
            f'{mode_k} z_t (b={b_step})',
            f'Orig g^(0)[{j_vis}] ({ROLE_NAMES[int(roles_k[j_vis])]})',
            f'RRST g^(t)[{j_vis}]',
            f'Oracle g*[{j_vis}]',
        ]
        panels = []
        for panel, title in zip(imgs, titles):
            im = Image.fromarray(panel)
            draw = ImageDraw.Draw(im)
            x0, y0, x1, y1 = draw.textbbox((4, 3), title)
            draw.rectangle((x0 - 2, y0 - 1, x1 + 2, y1 + 1), fill=(0, 0, 0))
            draw.text((4, 3), title, fill=(255, 255, 255))
            panels.append(np.asarray(im))
        rows_img.append(np.concatenate(panels, axis=1))

    if rows_img:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(rows_img, axis=0)).save(path)
        print(f'Saved decoded RRST subgoal visual comparison sheet -> {path}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='RRST counterfactual dataset directory')
    p.add_argument('--out', type=Path, required=True, help='Output directory for checkpoints and eval metrics')
    p.add_argument('--eval-only', action='store_true', help='Skip training and evaluate --checkpoint on holdout val')
    p.add_argument('--checkpoint', type=Path, default=None, help='Checkpoint path for --eval-only')
    p.add_argument('--decoder', type=Path, default=None, help='Optional LatentRGBDecoder checkpoint for visual sheet')
    p.add_argument('--gru-dim', type=int, default=384)
    p.add_argument('--model-dim', type=int, default=256)
    p.add_argument('--depth', type=int, default=3)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--unroll-k', type=int, default=4)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--warmup', type=int, default=400)
    p.add_argument('--ema', type=float, default=0.995)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--save-every', type=int, default=2500)
    p.add_argument('--tau', type=float, default=0.25)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--storage-dtype', choices=('float16', 'float32'), default='float16',
                   help='Dataset tensor storage on the device (batches are always float32)')
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    storage = dict(float16=torch.float16, float32=torch.float32)[args.storage_dtype]
    val_ds = RRSTDataset(args.data, 'val', device=device, storage_dtype=storage)

    if args.eval_only:
        ckpt_path = args.checkpoint or (args.out / 'model.pt')
        ema, info = load_rrst_updater(ckpt_path, device=device)
        metrics = evaluate_rrst(ema, val_ds, tau=args.tau)
        (args.out / 'eval_metrics.json').write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2), flush=True)
        if args.decoder and Path(args.decoder).exists():
            dec, _ = load_rrst_decoder(args.decoder, device=device)
            save_decoded_comparison_sheet(args.out / 'eval_subgoal_sheet.png', ema, dec, val_ds)
        return

    train_ds = RRSTDataset(args.data, 'train', device=device, storage_dtype=storage)
    cfg = RRSTConfig(
        latent_dim=train_ds.z_init.size(-1),
        probe_dim=train_ds.probe_seq.size(-1),
        gru_dim=args.gru_dim,
        model_dim=args.model_dim,
        depth=args.depth,
        heads=args.heads,
    )
    model = RRSTUpdater(cfg, z_mean=train_ds.z_mean, z_std=train_ds.z_std).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    decay_p, no_decay_p = [], []
    for name, prm in model.named_parameters():
        (decay_p if prm.ndim >= 2 and 'emb' not in name else no_decay_p).append(prm)
    opt = torch.optim.AdamW([
        dict(params=decay_p, weight_decay=args.weight_decay),
        dict(params=no_decay_p, weight_decay=0.0),
    ], lr=args.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))
    )

    n_params = sum(prm.numel() for prm in model.parameters())
    run_info = dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        config=asdict(cfg),
        parameters=n_params,
        train_anchors=len(train_ds),
        val_anchors=len(val_ds),
    )
    (args.out / 'run.json').write_text(json.dumps(run_info, indent=2))
    print(json.dumps(dict(stage='start_rrst_train', parameters=n_params,
                          train_anchors=len(train_ds), val_anchors=len(val_ds))), flush=True)

    gen = torch.Generator(device=device).manual_seed(args.seed)
    log_f = open(args.out / 'train-log.jsonl', 'a')
    best_val_mse = float('inf')
    t0 = time.time()
    running = defaultdict(float)
    run_count = 0

    for step in range(1, args.steps + 1):
        model.train()
        batch = train_ds.sample_batch(gen, args.batch)
        loss, stats = compute_rrst_loss(model, batch, unroll_k=args.unroll_k)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        sched.step()

        with torch.no_grad():
            ema_d = min(args.ema, (1.0 + step) / (10.0 + step))
            for ep_p, mp_p in zip(ema.parameters(), model.parameters()):
                ep_p.lerp_(mp_p, 1.0 - ema_d)

        for k, v in stats.items():
            running[k] += v
        running['grad'] += grad_norm
        run_count += 1

        if step % 100 == 0 or step == args.steps:
            row = dict(
                step=step,
                lr=round(sched.get_last_lr()[0], 6),
                steps_per_s=round(run_count / max(1e-6, time.time() - t0), 1),
                **{k: round(v / run_count, 5) for k, v in running.items()},
            )
            running.clear()
            run_count = 0
            t0 = time.time()

            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_rrst(ema, val_ds, tau=args.tau)
                row['eval'] = ev
                print(json.dumps(dict(
                    step=step, loss=row['loss'],
                    nom_mse=ev['nom_mse'], rrst_mse=ev['rrst_mse'],
                    red_pct=ev['mse_reduction_pct'],
                    hit_tau=f"{ev['nom_within_tau']:.3f}->{ev['rrst_within_tau']:.3f}",
                    gru_gain_pct=ev['gru_gain_pct'],
                )), flush=True)
                if ev['rrst_mse'] <= best_val_mse:
                    best_val_mse = ev['rrst_mse']
                    save_rrst_updater(args.out / 'best.pt', ema, dict(run_info, step=step, eval=ev))
                    save_rrst_updater(args.out / 'model.pt', ema, dict(run_info, step=step, eval=ev))

            log_f.write(json.dumps(row) + '\n')
            log_f.flush()

        if step % args.save_every == 0 or step == args.steps:
            save_rrst_updater(args.out / f'step-{step:06d}.pt', ema, dict(run_info, step=step))

    final_eval = evaluate_rrst(ema, val_ds, tau=args.tau)
    (args.out / 'eval_metrics.json').write_text(json.dumps(final_eval, indent=2))
    if not (args.out / 'model.pt').exists():
        save_rrst_updater(args.out / 'model.pt', ema, dict(run_info, step=args.steps, eval=final_eval))
    if args.decoder and Path(args.decoder).exists():
        dec, _ = load_rrst_decoder(args.decoder, device=device)
        save_decoded_comparison_sheet(args.out / 'eval_subgoal_sheet.png', ema, dec, val_ds)
    print(f'Finished RRST training -> {args.out / "model.pt"}', flush=True)


if __name__ == '__main__':
    main()
