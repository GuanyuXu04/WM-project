"""Latent -> RGB decoder for visualization only (ported from branch rrst, rrst_model.py).

Shows what a latent (e.g. a generated subgoal) encodes. Trained in branch rrst on 81k frame/latent
pairs of the same frozen encoder (checkpoints/rrst/decoder/model.pt). The encoder keeps hand pose,
finger state and box layout but little appearance, so decoded colours (table, boxes) are generic.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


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


def load_decoder(path, device='cuda'):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LatentRGBDecoder(DecoderConfig(**ckpt['config'])).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model, ckpt.get('info', {})
