"""Train and evaluate LatentRGBDecoder D_psi: R^192 -> (128, 256, 3) RGB for subgoal visualization.

Uses contrast/chroma-weighted L1 + MSE + spatial-gradient edge loss so small foreground objects
(the 4 colored boxes, green build zone, and white Sharpa hand fingers) reconstruct crisply.

Usage (Train):
    python -m assignment.training.planning.rrst_decoder \\
        --data dataset/rrst/train-cf --out checkpoints/rrst/decoder --steps 8000

Usage (Standalone Eval):
    python -m assignment.training.planning.rrst_decoder \\
        --data dataset/rrst/train-cf --out checkpoints/rrst/decoder \\
        --eval-only --checkpoint checkpoints/rrst/decoder/model.pt
"""
import argparse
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
    DecoderConfig, LatentRGBDecoder, load_rrst_decoder, save_rrst_decoder,
)


class DecoderPairData:
    """Memmap RGB + latent dataset created by rrst_data.py."""

    def __init__(self, data_dir: Path, subset: str):
        self.data_dir = Path(data_dir)
        with np.load(self.data_dir / 'decoder_latents.npz', allow_pickle=False) as f:
            all_z = f['z'].astype(np.float32)
            subsets = f['subset']
            self.frame_shape = tuple(int(x) for x in f['frame_shape'])
            self.z_mean = f['z_mean'].astype(np.float32)
            self.z_std = f['z_std'].astype(np.float32)
        self.frames = np.memmap(
            self.data_dir / 'decoder_frames.u8', dtype=np.uint8, mode='r',
            shape=(len(all_z), *self.frame_shape),
        )
        sel = np.flatnonzero(subsets == subset)
        if len(sel) == 0:
            sel = np.arange(len(all_z))
        self.indices = sel
        self.z = all_z[sel]

    def __len__(self):
        return len(self.indices)

    def sample(self, rng: np.random.Generator, batch_size: int, device: torch.device):
        pick = rng.integers(0, len(self.indices), size=batch_size)
        rgb = torch.from_numpy(np.array(self.frames[self.indices[pick]], copy=True)).to(device)
        rgb = rgb.permute(0, 3, 1, 2).float() / 255.0
        z = torch.from_numpy(self.z[pick]).to(device)
        return z, rgb


def decoder_loss(pred: torch.Tensor, target: torch.Tensor):
    """Foreground/edge-weighted L1 + MSE + spatial-gradient L1 loss on [0, 1] RGB (B, 3, H, W)."""
    # Compute chroma + spatial contrast weight so boxes, green pad, and white hand get 3x emphasis
    chroma = target.max(dim=1, keepdim=True).values - target.min(dim=1, keepdim=True).values
    lum = target.mean(dim=1, keepdim=True)
    gx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    gy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    edge_mag = F.pad(gx_t.abs().mean(1, keepdim=True), (0, 1, 0, 0)) + F.pad(gy_t.abs().mean(1, keepdim=True), (0, 0, 0, 1))
    fg_weight = 1.0 + 3.0 * (chroma > 0.12).float() + 2.0 * (lum > 0.45).float() + 3.0 * edge_mag.clamp(max=0.5)

    l1 = ((pred - target).abs() * fg_weight).mean()
    mse = ((pred - target).square() * fg_weight).mean()

    gx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    grad_l1 = (gx_p - gx_t).abs().mean() + (gy_p - gy_t).abs().mean()

    total = l1 + 0.5 * mse + 0.35 * grad_l1
    return total, dict(loss=float(total.detach()), l1=float(l1.detach()), grad_l1=float(grad_l1.detach()))


@torch.no_grad()
def evaluate_decoder(model: LatentRGBDecoder, val_data: DecoderPairData, device: torch.device, preview_path: Path = None):
    from PIL import Image

    model.eval()
    n = min(len(val_data), 1024)
    step = max(1, len(val_data) // n)
    sel = np.arange(0, len(val_data), step)[:n]

    mse_list, mae_list, fg_mse_list = [], [], []
    preview_gt, preview_pr = [], []

    for i in range(0, len(sel), 64):
        sub = sel[i:i + 64]
        z = torch.from_numpy(val_data.z[sub]).to(device)
        gt_u8 = np.array(val_data.frames[val_data.indices[sub]], copy=True)
        gt = torch.from_numpy(gt_u8).to(device).permute(0, 3, 1, 2).float() / 255.0
        pr = model(z).clamp(0.0, 1.0)

        diff = pr - gt
        mse_list.append(diff.square().mean(dim=(1, 2, 3)).cpu().numpy())
        mae_list.append((diff.abs().mean(dim=(1, 2, 3)) * 255.0).cpu().numpy())

        chroma = gt.max(dim=1).values - gt.min(dim=1).values
        lum = gt.mean(dim=1)
        fg = (chroma > 0.12) | (lum > 0.45)
        if fg.any():
            fg_mse_list.append(diff.permute(0, 2, 3, 1)[fg].square().mean().item())

        if len(preview_gt) < 8:
            take = min(8 - len(preview_gt), len(gt_u8))
            preview_gt.extend(list(gt_u8[:take]))
            pr_u8 = (pr[:take] * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            preview_pr.extend(list(pr_u8))

    mse_val = float(np.concatenate(mse_list).mean())
    fg_mse_val = float(np.mean(fg_mse_list)) if fg_mse_list else mse_val
    psnr = -10.0 * math.log10(max(mse_val, 1e-10))
    fg_psnr = -10.0 * math.log10(max(fg_mse_val, 1e-10))
    mae_255 = float(np.concatenate(mae_list).mean())

    if preview_path is not None and preview_gt:
        rows = [np.concatenate([g, p], axis=1) for g, p in zip(preview_gt, preview_pr)]
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(rows, axis=0)).save(preview_path)

    return dict(
        samples=int(len(sel)),
        psnr_db=round(psnr, 2),
        fg_psnr_db=round(fg_psnr, 2),
        mae_uint8=round(mae_255, 2),
        mse=round(mse_val, 6),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True, help='RRST dataset dir containing decoder_frames.u8 & decoder_latents.npz')
    p.add_argument('--out', type=Path, required=True, help='Output directory for decoder checkpoints & previews')
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--checkpoint', type=Path, default=None)
    p.add_argument('--cond-dim', type=int, default=384)
    p.add_argument('--base-ch', type=int, default=256)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=4e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--warmup', type=int, default=300)
    p.add_argument('--ema', type=float, default=0.995)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--save-every', type=int, default=2000)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    val_data = DecoderPairData(args.data, 'val')
    if args.eval_only:
        ckpt_path = args.checkpoint or (args.out / 'model.pt')
        ema, _ = load_rrst_decoder(ckpt_path, device=device)
        ev = evaluate_decoder(ema, val_data, device, preview_path=args.out / 'eval_recon_preview.png')
        (args.out / 'eval_metrics.json').write_text(json.dumps(ev, indent=2))
        print(json.dumps(ev, indent=2), flush=True)
        return

    train_data = DecoderPairData(args.data, 'train')
    cfg = DecoderConfig(
        latent_dim=train_data.z.shape[-1],
        cond_dim=args.cond_dim,
        base_ch=args.base_ch,
        image_h=train_data.frame_shape[0],
        image_w=train_data.frame_shape[1],
    )
    model = LatentRGBDecoder(cfg, z_mean=train_data.z_mean, z_std=train_data.z_std).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))
    )

    n_params = sum(prm.numel() for prm in model.parameters())
    run_info = dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        config=asdict(cfg),
        parameters=n_params,
        train_pairs=len(train_data),
        val_pairs=len(val_data),
    )
    (args.out / 'run.json').write_text(json.dumps(run_info, indent=2))
    print(json.dumps(dict(stage='start_decoder_train', parameters=n_params,
                          train_pairs=len(train_data), val_pairs=len(val_data))), flush=True)

    rng = np.random.default_rng(args.seed)
    log_f = open(args.out / 'train-log.jsonl', 'a')
    best_psnr = -1e9
    t0 = time.time()
    acc_loss, acc_n = 0.0, 0

    for step in range(1, args.steps + 1):
        model.train()
        z, gt = train_data.sample(rng, args.batch, device)
        with torch.autocast('cuda', torch.bfloat16, enabled=(device.type == 'cuda' and torch.cuda.is_bf16_supported())):
            pred = model(z)
            loss, stats = decoder_loss(pred.float(), gt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            ema_d = min(args.ema, (1.0 + step) / (10.0 + step))
            for ep_p, mp_p in zip(ema.parameters(), model.parameters()):
                ep_p.lerp_(mp_p, 1.0 - ema_d)

        acc_loss += stats['loss']
        acc_n += 1

        if step % 100 == 0 or step == args.steps:
            row = dict(
                step=step,
                loss=round(acc_loss / acc_n, 5),
                lr=round(sched.get_last_lr()[0], 6),
                steps_per_s=round(acc_n / max(1e-6, time.time() - t0), 1),
            )
            acc_loss, acc_n, t0 = 0.0, 0, time.time()
            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate_decoder(ema, val_data, device, preview_path=args.out / 'recon_preview.png')
                row['eval'] = ev
                print(json.dumps(dict(step=step, loss=row['loss'], psnr_db=ev['psnr_db'],
                                      fg_psnr_db=ev['fg_psnr_db'], mae_u8=ev['mae_uint8'])), flush=True)
                if ev['fg_psnr_db'] >= best_psnr:
                    best_psnr = ev['fg_psnr_db']
                    save_rrst_decoder(args.out / 'best.pt', ema, dict(run_info, step=step, eval=ev))
                    save_rrst_decoder(args.out / 'model.pt', ema, dict(run_info, step=step, eval=ev))
            log_f.write(json.dumps(row) + '\n')
            log_f.flush()

        if step % args.save_every == 0 or step == args.steps:
            save_rrst_decoder(args.out / f'step-{step:06d}.pt', ema, dict(run_info, step=step))

    final_ev = evaluate_decoder(ema, val_data, device, preview_path=args.out / 'recon_preview.png')
    (args.out / 'eval_metrics.json').write_text(json.dumps(final_ev, indent=2))
    if not (args.out / 'model.pt').exists():
        save_rrst_decoder(args.out / 'model.pt', ema, dict(run_info, step=args.steps, eval=final_ev))
    print(f'Finished LatentRGBDecoder training -> {args.out / "model.pt"}', flush=True)


if __name__ == '__main__':
    main()
