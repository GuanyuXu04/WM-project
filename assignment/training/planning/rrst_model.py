"""Core models and subgoal-layout utilities for Recursive Residual Subgoal Transport (RRST).

RRST upgrades a static reference subgoal sequence G^(0) in R^{M x d} into a closed-loop,
state-conditioned subgoal belief state (G^(t), r_t, m_t) updated online after every executed
action block:
  1. Orthogonal plan residual e_t^plan and 1-step world-model dynamics surprise e_t^dyn
     separate off-manifold world shifts (off-center tower, object permutation, slip/drop pose
     change) from normal tangential progress along the active subgoal transition.
  2. GRU_theta accumulates historical world-configuration shifts into a recurrent state r_t.
  3. Delta_theta (a self- + cross-attention Transformer anchored on G^(0) and conditioned on
     G^(t-1), z_t, z_0, and r_t) transports future subgoals onto the current world manifold
     without multi-hundred-step autoregressive drift.
  4. LatentRGBDecoder D_psi maps updated latents g_j^(t) in R^d back to 128x256 RGB images
     for transparent visual inspection in evaluation videos and diagnostic sheets.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROLE_PRE_GRASP = 0
ROLE_CARRY_START = 1
ROLE_CARRY_MID = 2
ROLE_CARRY_END = 3
ROLE_POST_PLACE = 4
NUM_ROLES = 5
NUM_STAGES = 4


@dataclass
class SubgoalLayout:
    """Structural coordinates of an every-N subgoal sequence G^(0) of length M."""
    stage_id: np.ndarray        # (M,) int64 in 0..3
    role_id: np.ndarray         # (M,) int64 in 0..4
    rel_pos: np.ndarray         # (M,) float32 in [0, 1] within each stage
    hold_mask: np.ndarray       # (M,) bool
    stage_entry: np.ndarray     # (4,) int64 first subgoal index of each stage
    stage_carry_start: np.ndarray  # (4,) int64 first held index of each stage
    stage_carry_end: np.ndarray    # (4,) int64 last held index of each stage
    stage_end: np.ndarray       # (4,) int64 last subgoal index belonging to each stage


def find_hold_stretches(gh, count_probs=None, n_stages=NUM_STAGES):
    """Extract 4 contiguous held stretches [(h0, h1), ...] from boolean holding list gh."""
    gh = [bool(x) for x in gh]
    n = len(gh)
    stretches = []
    j = 0
    while j < n:
        if gh[j]:
            j0 = j
            while j + 1 < n and gh[j + 1]:
                j += 1
            stretches.append((j0, j))
        j += 1
    if not stretches:
        # Degenerate fallback: split evenly into n_stages
        edges = np.linspace(0, n, n_stages + 1, dtype=int)
        return [(int(edges[s]), max(int(edges[s]), int(edges[s + 1]) - 1)) for s in range(n_stages)]
    if len(stretches) != n_stages and count_probs is not None:
        cp = np.asarray(count_probs)
        by_k = {}
        for j0, j1 in stretches:
            k = int(cp[j0:j1 + 1].mean(0).argmax())
            k = min(max(k, 0), n_stages - 1)
            if k not in by_k or j0 > by_k.get(k - 1, (j0,))[0]:
                by_k[k] = (j0, j1)
        picked = []
        for k in range(n_stages):
            cand = by_k.get(k, stretches[min(k, len(stretches) - 1)])
            if picked and cand[0] <= picked[-1][0]:
                cand = next((s for s in stretches if s[0] > picked[-1][0]), picked[-1])
            if not picked or cand[0] > picked[-1][0]:
                picked.append(cand)
        stretches = picked
    while len(stretches) < n_stages:
        stretches.append(stretches[-1])
    if len(stretches) > n_stages:
        stretches = stretches[:n_stages]
    return stretches


def decompose_subgoals(gh, count_probs=None):
    """Assign each subgoal j in 0..M-1 its (stage_id, role_id, rel_pos) and stage boundaries."""
    gh_bool = np.asarray(gh, dtype=bool)
    m_len = len(gh_bool)
    stretches = find_hold_stretches(gh_bool, count_probs, NUM_STAGES)

    # Stage s starts at max(0, h0_s - 1) if that frame is unheld and after previous carry_end,
    # except stage 0 always starts at 0.
    entries = [0]
    for s in range(1, NUM_STAGES):
        prev_h1 = stretches[s - 1][1]
        h0_s = stretches[s][0]
        # Reserve one pre_grasp frame right before h0_s whenever available after prev_h1 + 1
        if h0_s - 1 > prev_h1 + 1:
            entries.append(h0_s - 1)
        elif h0_s > prev_h1:
            entries.append(h0_s if gh_bool[h0_s - 1] else h0_s - 1)
        else:
            entries.append(min(h0_s, m_len - 1))
    ends = [max(entries[s], entries[s + 1] - 1) for s in range(NUM_STAGES - 1)] + [m_len - 1]

    stage_id = np.zeros(m_len, dtype=np.int64)
    role_id = np.full(m_len, ROLE_POST_PLACE, dtype=np.int64)
    rel_pos = np.zeros(m_len, dtype=np.float32)

    for s in range(NUM_STAGES):
        a, b = entries[s], ends[s]
        h0, h1 = stretches[s]
        span = max(1, b - a)
        for j in range(a, b + 1):
            stage_id[j] = s
            rel_pos[j] = float(j - a) / float(span)
            if j < h0:
                role_id[j] = ROLE_PRE_GRASP
            elif j <= h1:
                if j == h1:
                    role_id[j] = ROLE_CARRY_END
                elif j == h0:
                    role_id[j] = ROLE_CARRY_START
                else:
                    role_id[j] = ROLE_CARRY_MID
            else:
                role_id[j] = ROLE_POST_PLACE

    return SubgoalLayout(
        stage_id=stage_id,
        role_id=role_id,
        rel_pos=rel_pos,
        hold_mask=gh_bool,
        stage_entry=np.asarray(entries, dtype=np.int64),
        stage_carry_start=np.asarray([s[0] for s in stretches], dtype=np.int64),
        stage_carry_end=np.asarray([s[1] for s in stretches], dtype=np.int64),
        stage_end=np.asarray(ends, dtype=np.int64),
    )


def project_segment_residual(z, p, q):
    """Orthogonal residual z - Pi_{[p, q]}(z) stripping tangential progress along [p, q].

    z, p, q: (..., d) tensors. Returns e_plan of shape (..., d).
    """
    v = q - p
    vv = v.square().sum(dim=-1, keepdim=True).clamp(min=1e-8)
    alpha = ((z - p) * v).sum(dim=-1, keepdim=True) / vv
    alpha = alpha.clamp(0.0, 1.0)
    z_proj = p + alpha * v
    return z - z_proj


def active_segment_residual(z, z_init, goals, m_idx):
    """Orthogonal residual of z (B, d) against active segment [g_{m-1}, g_m] (or [z_init, g_0]).

    goals: (B, M, d), m_idx: (B,) long tensor in 0..M-1.
    """
    b_idx = torch.arange(z.size(0), device=z.device)
    m_clamped = m_idx.clamp(min=0, max=goals.size(1) - 1)
    q = goals[b_idx, m_clamped]
    prev_m = (m_clamped - 1).clamp(min=0)
    p_goal = goals[b_idx, prev_m]
    p = torch.where((m_clamped > 0).unsqueeze(-1), p_goal, z_init)
    return project_segment_residual(z, p, q)


def manifold_nominal_residual(z, z_init, g_nom, mask=None):
    """Minimum orthogonal residual from z (..., d) to any valid segment of nominal polyline [z_init, g_nom].

    z: (B, T, d) or (B, d); z_init: (B, d); g_nom: (B, M, d); mask: optional (B, M) bool.
    Returns e_nom of same shape as z.
    """
    squeeze_t = False
    if z.ndim == 2:
        z = z.unsqueeze(1)
        squeeze_t = True
    b, t_len, d = z.shape
    m_len = g_nom.size(1)
    poly_p = torch.cat([z_init.unsqueeze(1), g_nom[:, :-1]], dim=1)  # (B, M, d)
    poly_q = g_nom  # (B, M, d)
    res = project_segment_residual(z[:, :, None, :], poly_p[:, None, :, :], poly_q[:, None, :, :])  # (B, T, M, d)
    dist2 = res.square().sum(dim=-1)  # (B, T, M)
    if mask is not None:
        dist2 = dist2.masked_fill(~mask[:, None, :], float('inf'))
    best_j = dist2.argmin(dim=-1)  # (B, T)
    gather_idx = best_j.unsqueeze(-1).unsqueeze(-1).expand(b, t_len, 1, d)
    out = res.gather(dim=2, index=gather_idx).squeeze(2)
    return out.squeeze(1) if squeeze_t else out


# ----------------------------------------------------------------------------- RRST Updater (GRU_theta + Delta_theta)


@dataclass
class RRSTConfig:
    latent_dim: int = 192
    probe_dim: int = 7          # [p_hold, p_contact, p_count(0..4)]
    gru_dim: int = 384
    model_dim: int = 256
    depth: int = 3
    heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.05
    gate_scale: float = 0.35    # scale of normalized residual norm at which smooth gate saturates


class TransportBlock(nn.Module):
    """Pre-LN Transformer block with subgoal bidirectional self-attention + context cross-attention."""

    def __init__(self, dim, heads, mlp_dim, dropout=0.05):
        super().__init__()
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ca = nn.LayerNorm(dim)
        self.norm_mem = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, mem, key_padding_mask=None):
        # x: (B, M, D), mem: (B, C, D), key_padding_mask: (B, M) bool where True = padded/invalid
        q_sa = self.norm_sa(x)
        sa_out, _ = self.self_attn(q_sa, q_sa, q_sa, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + sa_out
        ca_out, _ = self.cross_attn(self.norm_ca(x), self.norm_mem(mem), self.norm_mem(mem), need_weights=False)
        x = x + ca_out
        x = x + self.ff(self.norm_ff(x))
        return x


class RRSTUpdater(nn.Module):
    """Online recursive subgoal updater combining GRU_theta belief filtering and Delta_theta transport."""

    def __init__(self, cfg: RRSTConfig, z_mean=None, z_std=None):
        super().__init__()
        self.cfg = cfg
        d = cfg.latent_dim
        m_dim = cfg.model_dim

        self.register_buffer('z_mean', torch.zeros(d) if z_mean is None else torch.as_tensor(z_mean, dtype=torch.float32))
        self.register_buffer('z_std', torch.ones(d) if z_std is None else torch.as_tensor(z_std, dtype=torch.float32))

        # 1. GRU_theta: processes per-step [z_t_norm, z_0_norm, e_nom_norm, e_dyn_norm, probe_feats]
        gru_in_dim = 4 * d + cfg.probe_dim
        self.gru_in = nn.Sequential(
            nn.Linear(gru_in_dim, cfg.gru_dim),
            nn.LayerNorm(cfg.gru_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(cfg.gru_dim, cfg.gru_dim, num_layers=1, batch_first=True)

        # 2. Context token projections for Cross-Attention (4 specialized memory tokens)
        self.ctx_z0 = nn.Sequential(nn.Linear(d, m_dim), nn.LayerNorm(m_dim))
        self.ctx_zt = nn.Sequential(nn.Linear(d + cfg.probe_dim, m_dim), nn.LayerNorm(m_dim))
        self.ctx_rt = nn.Sequential(nn.Linear(cfg.gru_dim, m_dim), nn.LayerNorm(m_dim))
        self.ctx_err = nn.Sequential(nn.Linear(2 * d + cfg.probe_dim, m_dim), nn.LayerNorm(m_dim))
        self.ctx_type_emb = nn.Parameter(torch.randn(1, 4, m_dim) * 0.02)

        # 3. Subgoal query embedding: [g_nom_norm, g_prev_norm, (g_prev - g_nom)_norm] + structural embeddings
        self.stage_emb = nn.Embedding(NUM_STAGES, m_dim)
        self.role_emb = nn.Embedding(NUM_ROLES, m_dim)
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, m_dim),  # [rel_pos, (j - m_active)/16, is_future_flag]
            nn.SiLU(),
            nn.Linear(m_dim, m_dim),
        )
        self.goal_in = nn.Sequential(
            nn.Linear(3 * d, m_dim),
            nn.LayerNorm(m_dim),
        )

        # 4. Delta_theta Transformer layers + residual head
        self.blocks = nn.ModuleList(
            TransportBlock(m_dim, cfg.heads, m_dim * cfg.mlp_ratio, cfg.dropout)
            for _ in range(cfg.depth)
        )
        self.out_norm = nn.LayerNorm(m_dim)
        self.out_head = nn.Linear(m_dim, d)
        self.gate_head = nn.Sequential(
            nn.Linear(cfg.gru_dim + d, m_dim // 2),
            nn.SiLU(),
            nn.Linear(m_dim // 2, 1),
            nn.Sigmoid(),
        )

        # Zero-init output head so untrained model is exact identity G^(t) == G^(0)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def norm_z(self, z):
        return (z - self.z_mean) / self.z_std.clamp(min=1e-6)

    def norm_diff(self, dz):
        return dz / self.z_std.clamp(min=1e-6)

    def init_hidden(self, batch_size, device=None):
        device = device or self.z_mean.device
        return torch.zeros(1, batch_size, self.cfg.gru_dim, device=device, dtype=torch.float32)

    def forward_gru_sequence(self, z_seq, z_init, e_nom_seq, e_dyn_seq, probe_seq, h0=None):
        """Run GRU_theta over a sequence of T steps.

        z_seq, e_nom_seq, e_dyn_seq: (B, T, d) raw latent units
        z_init: (B, d) raw latent units
        probe_seq: (B, T, probe_dim)
        Returns (r_seq (B, T, gru_dim), h_n (1, B, gru_dim)).
        """
        b, t_len, _ = z_seq.shape
        z_n = self.norm_z(z_seq)
        z0_n = self.norm_z(z_init).unsqueeze(1).expand(b, t_len, -1)
        en_n = self.norm_diff(e_nom_seq)
        ed_n = self.norm_diff(e_dyn_seq)
        x = torch.cat([z_n, z0_n, en_n, ed_n, probe_seq], dim=-1)
        x_emb = self.gru_in(x)
        if h0 is None:
            h0 = self.init_hidden(b, z_seq.device)
        if z_seq.is_cuda and not torch.cuda.is_current_stream_capturing():
            self.gru.flatten_parameters()
        r_seq, h_n = self.gru(x_emb, h0)
        return r_seq, h_n

    def transport_step(self, g_nom, g_prev, z_t, z_init, r_t, e_plan, e_dyn, probe_t,
                       stage_id, role_id, rel_pos, m_active, goal_mask=None):
        """Apply Delta_theta at one replanning step to produce updated subgoals G^(t).

        g_nom, g_prev: (B, M, d) raw latents
        z_t, z_init, e_plan, e_dyn: (B, d) raw latents
        r_t: (B, gru_dim)
        probe_t: (B, probe_dim)
        stage_id, role_id: (B, M) long; rel_pos: (B, M) float; m_active: (B,) long
        goal_mask: optional (B, M) bool (True = valid subgoal token, False = padding)
        Returns g_new (B, M, d), delta_raw (B, M, d), gate (B, 1, 1).
        """
        b, m_len, _ = g_nom.shape
        gn_n = self.norm_z(g_nom)
        gp_n = self.norm_z(g_prev)
        gd_n = gp_n - gn_n

        z0_n = self.norm_z(z_init)
        zt_n = self.norm_z(z_t)
        ep_n = self.norm_diff(e_plan)
        ed_n = self.norm_diff(e_dyn)

        # Build 4 context tokens
        c0 = self.ctx_z0(z0_n)
        c1 = self.ctx_zt(torch.cat([zt_n, probe_t], dim=-1))
        c2 = self.ctx_rt(r_t)
        c3 = self.ctx_err(torch.cat([ep_n, ed_n, probe_t], dim=-1))
        mem = torch.stack([c0, c1, c2, c3], dim=1) + self.ctx_type_emb  # (B, 4, D)

        # Build M subgoal query tokens
        j_idx = torch.arange(m_len, device=g_nom.device, dtype=torch.float32)[None, :]  # (1, M)
        m_act_f = m_active.to(torch.float32)[:, None]
        rel_active = (j_idx - m_act_f) / 16.0
        is_future = (j_idx >= m_act_f).to(torch.float32)
        pos_feat = torch.stack([rel_pos, rel_active.expand(b, m_len), is_future.expand(b, m_len)], dim=-1)

        q = (self.goal_in(torch.cat([gn_n, gp_n, gd_n], dim=-1))
             + self.stage_emb(stage_id.clamp(0, NUM_STAGES - 1))
             + self.role_emb(role_id.clamp(0, NUM_ROLES - 1))
             + self.pos_mlp(pos_feat))

        pad_mask = (~goal_mask) if goal_mask is not None else None
        for blk in self.blocks:
            q = blk(q, mem, key_padding_mask=pad_mask)

        delta_norm = self.out_head(self.out_norm(q))  # (B, M, d)

        # Smooth vanish-at-zero residual envelope * learned confidence gate
        err_rms = (ep_n.square().mean(dim=-1, keepdim=True) + ed_n.square().mean(dim=-1, keepdim=True)).sqrt()
        r_rms = r_t.square().mean(dim=-1, keepdim=True).sqrt()
        envelope = torch.tanh((err_rms + 0.5 * r_rms) / max(self.cfg.gate_scale, 1e-4))  # (B, 1)
        learned_gate = self.gate_head(torch.cat([r_t, ep_n], dim=-1))  # (B, 1)
        gate = (envelope * learned_gate).unsqueeze(-1)  # (B, 1, 1)

        delta_raw = gate * delta_norm * self.z_std[None, None, :]
        if goal_mask is not None:
            delta_raw = delta_raw * goal_mask.unsqueeze(-1).to(delta_raw.dtype)
        g_new = g_nom + delta_raw
        return g_new, delta_raw, gate


# ----------------------------------------------------------------------------- Latent-to-RGB Decoder D_psi


@dataclass
class DecoderConfig:
    latent_dim: int = 192
    cond_dim: int = 384
    base_ch: int = 256
    image_h: int = 128
    image_w: int = 256


class FiLMResBlock(nn.Module):
    """Residual conv block modulated via FiLM (scale + shift) from latent conditioning vector."""

    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(min(16, out_ch), out_ch, affine=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(16, out_ch), out_ch, affine=False)
        self.film = nn.Linear(cond_dim, 4 * out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        g1, b1, g2, b2 = self.film(cond).unsqueeze(-1).unsqueeze(-1).chunk(4, dim=1)
        h = F.silu(self.norm1(self.conv1(x)) * (1.0 + g1) + b1)
        h = F.silu(self.norm2(self.conv2(h)) * (1.0 + g2) + b2)
        return self.skip(x) + h


class LatentRGBDecoder(nn.Module):
    """Maps world-model latents z in R^192 -> reconstructed tiled (128, 256, 3) RGB images."""

    def __init__(self, cfg: DecoderConfig, z_mean=None, z_std=None):
        super().__init__()
        self.cfg = cfg
        d = cfg.latent_dim
        c_dim = cfg.cond_dim
        ch = cfg.base_ch

        self.register_buffer('z_mean', torch.zeros(d) if z_mean is None else torch.as_tensor(z_mean, dtype=torch.float32))
        self.register_buffer('z_std', torch.ones(d) if z_std is None else torch.as_tensor(z_std, dtype=torch.float32))

        self.cond_mlp = nn.Sequential(
            nn.Linear(d, c_dim),
            nn.LayerNorm(c_dim),
            nn.SiLU(),
            nn.Linear(c_dim, c_dim),
            nn.SiLU(),
        )
        # Project latent directly into an 8x16 spatial canvas + learned positional basis
        self.spatial_proj = nn.Linear(c_dim, ch * 8 * 16)
        self.spatial_pos = nn.Parameter(torch.randn(1, ch, 8, 16) * 0.02)

        # Upsample stages: 8x16 -> 16x32 -> 32x64 -> 64x128 -> 128x256
        self.stage0 = FiLMResBlock(ch, ch, c_dim)
        self.stage1 = FiLMResBlock(ch, ch, c_dim)           # 16x32
        self.stage2 = FiLMResBlock(ch, ch // 2, c_dim)      # 32x64
        self.stage3 = FiLMResBlock(ch // 2, ch // 4, c_dim) # 64x128
        self.stage4 = FiLMResBlock(ch // 4, ch // 4, c_dim) # 128x256
        self.to_rgb = nn.Sequential(
            nn.GroupNorm(8, ch // 4),
            nn.SiLU(),
            nn.Conv2d(ch // 4, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z):
        """z: (B, d) raw latent -> float32 RGB in [0, 1] of shape (B, 3, 128, 256)."""
        z_n = (z.float() - self.z_mean) / self.z_std.clamp(min=1e-6)
        cond = self.cond_mlp(z_n)
        h = self.spatial_proj(cond).view(z.size(0), self.cfg.base_ch, 8, 16) + self.spatial_pos
        h = self.stage0(h, cond)
        for stage in (self.stage1, self.stage2, self.stage3, self.stage4):
            h = F.interpolate(h, scale_factor=2.0, mode='bilinear', align_corners=False)
            h = stage(h, cond)
        return self.to_rgb(h)

    @torch.no_grad()
    def decode_uint8(self, z):
        """z: (..., d) raw latent -> uint8 numpy array (..., 128, 256, 3)."""
        orig_shape = z.shape[:-1]
        z_flat = torch.as_tensor(z, dtype=torch.float32, device=self.z_mean.device).reshape(-1, z.shape[-1])
        outs = []
        for i in range(0, len(z_flat), 64):
            rgb = self.forward(z_flat[i:i + 64])  # (b, 3, H, W)
            outs.append((rgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
        arr = np.concatenate(outs, axis=0)
        return arr.reshape(*orig_shape, self.cfg.image_h, self.cfg.image_w, 3)


# ----------------------------------------------------------------------------- Save / Load


def save_rrst_updater(path, model: RRSTUpdater, info: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        kind='rrst_updater',
        config=asdict(model.cfg),
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        info=info,
    ), path)


def load_rrst_updater(path, device='cuda'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = RRSTUpdater(RRSTConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt.get('info', {})


def save_rrst_decoder(path, model: LatentRGBDecoder, info: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        kind='rrst_decoder',
        config=asdict(model.cfg),
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        info=info,
    ), path)


def load_rrst_decoder(path, device='cuda'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LatentRGBDecoder(DecoderConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt.get('info', {})
