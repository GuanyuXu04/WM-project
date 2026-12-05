"""'Box in hand' probe on frozen world-model latents (loader only; trained on the vec-eval branch,
planning/probe.py). Used by goal-fwd scoring: checkpoints/probe/holding-mlp-c1.pt."""
import torch
from torch import nn


def make_model(kind, dim):
    if kind == 'linear':
        return nn.Linear(dim, 1)
    return nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 1))


class HoldingProbe:
    """prob(z) for raw latents shaped (context, d) or (n, context, d) (use (n, 1, d) for context 1)."""

    def __init__(self, path, device='cpu'):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.cfg = ck['cfg']
        self.model = make_model(self.cfg['model'], len(ck['mean'])).to(device)
        self.model.load_state_dict(ck['state_dict'])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor(ck['mean'], device=device)
        self.std = torch.tensor(ck['std'], device=device)
        self.threshold = ck['threshold']
        self.context = self.cfg['context']

    @torch.no_grad()
    def prob(self, z):
        z = torch.as_tensor(z, dtype=torch.float32, device=self.mean.device)
        x = z.reshape(*z.shape[:-2], -1)
        return torch.sigmoid(self.model((x-self.mean)/self.std)).squeeze(-1)

    @torch.no_grad()
    def prob_latents(self, z):
        """Per-latent probability for raw latents (..., d) (context-1 probes)."""
        return torch.sigmoid(self.model((z-self.mean)/self.std)).squeeze(-1)
