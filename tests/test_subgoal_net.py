"""Subgoal network (subgoal_net.py, g1 only) and its trainer (train_subgoal.py)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from assignment.training.subgoal.labels import TYPES
from assignment.training.subgoal.subgoal_net import (SubgoalNet, SubgoalNetConfig, load_subgoal_net,
                                                     save_subgoal_net)
from assignment.training.subgoal.train_subgoal import Data, main, subgoal_loss, switch_distances

D = 192


def small_net(context=3, seed=0):
    torch.manual_seed(seed)
    return SubgoalNet(SubgoalNetConfig(latent_dim=D, context=context, width=32, depth=2))


def randomize_head(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.head.weight.copy_(.1*torch.randn(model.head.weight.shape, generator=g))
        model.head.bias.copy_(.1*torch.randn(model.head.bias.shape, generator=g))


def write_data(path, rng):
    """subgoal-data-v1 folder (as pack.py writes it) with three episodes: scenes 1 and 2 (train, 12 frames
    each) and scene 3 (val, 8 frames); a new subgoal every 4 blocks; one non-finite g1 row in scene 2."""
    lengths, seeds, splits = [12, 12, 8], [1, 2, 3], ['train', 'train', 'val']
    F = sum(lengths)
    z = rng.normal(size=(F, D)).astype(np.float16)
    g1 = np.zeros((F, D), np.float16)
    type1, box1 = np.zeros(F, np.int8), np.zeros(F, np.int8)
    flags, episode = np.zeros(F, np.uint16), np.zeros(F, np.int32)
    episodes, start = [], 0
    for i, (n, seed, split) in enumerate(zip(lengths, seeds, splits)):
        seg = np.arange(n)//4
        targets = rng.normal(size=(seg.max()+1, D)).astype(np.float16)
        sl = slice(start, start+n)
        g1[sl] = targets[seg]
        type1[sl], box1[sl] = seg % len(TYPES), i
        flags[start+n//2:start+n] = 1
        episode[sl] = 100+i                       # episode ids, not list positions
        episodes.append(dict(id=100+i, scene_seed=seed, sample_seed=0, split=split, condition='rule',
                             start=start, length=n))
        start += n
    g1[23] = np.nan
    for k, v in dict(z=z, g1=g1, type1=type1, box1=box1, flags=flags, episode=episode).items():
        np.save(path/f'{k}.npy', v)
    (path/'index.json').write_text(json.dumps(dict(schema='subgoal-data-v1', encoder='enc.pt', gap2=39.6,
                                                   episodes=episodes)))
    return z, g1


class SubgoalNetTest(unittest.TestCase):
    def test_shapes_and_untrained_net_holds(self):
        for context in (1, 3):
            model = small_net(context)
            ctx = torch.randn(5, context, D)
            out = model.predict_all(ctx)
            self.assertEqual(set(out), {'goal'})
            self.assertEqual(out['goal'].shape, (5, D))
            self.assertFalse(out['goal'].requires_grad)
            # zero-initialised head: an untrained net predicts the current latent
            self.assertTrue(torch.equal(out['goal'], ctx[:, -1]))
            self.assertEqual(model.cfg.context, context)

    def test_residual_parametrization(self):
        mean, std = torch.randn(D), torch.rand(D)+.5
        a, b = small_net(), small_net()
        randomize_head(a)
        b.load_state_dict(a.state_dict())
        a.set_normalization(mean, std)                # b keeps mean 0, std 1
        x = torch.randn(4, 3, D)
        ctx_a = mean+std*x                            # the same z-scored input for both nets
        # g1 = z_now + r * z_std with the same residual r
        self.assertTrue(torch.allclose(a(ctx_a)-ctx_a[:, -1], (b(x)-x[:, -1])*std, atol=1e-5))
        with torch.no_grad():                         # constant residual: bias 1
            a.head.weight.zero_()
            a.head.bias.fill_(1.)
        self.assertTrue(torch.allclose(a(ctx_a), ctx_a[:, -1]+std, atol=1e-5))

    def test_loss_is_plain_l2(self):
        model = small_net()
        randomize_head(model)
        ctx, g1 = torch.randn(6, 3, D), torch.randn(6, D)
        loss, terms = subgoal_loss(model, ctx, g1)
        p1 = model(ctx)
        self.assertTrue(torch.allclose(loss, (p1-g1).square().sum(-1).mean(), rtol=1e-5))
        loss.backward()
        self.assertGreater(float(model.head.weight.grad.abs().sum()), 0)
        zs = ((p1-g1)/model.z_std).square().sum(-1).mean()
        self.assertAlmostEqual(terms['loss_z'], float(zs), delta=1e-3*float(zs))

    def test_save_load_round_trip(self):
        model = small_net(context=1)
        randomize_head(model)
        model.set_normalization(torch.randn(D), torch.rand(D)+.5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'net.pt'
            save_subgoal_net(path, model, dict(gap2=39.6, note='x'))
            loaded, info = load_subgoal_net(path, 'cpu')
        self.assertEqual(info, dict(gap2=39.6, note='x'))
        self.assertEqual(loaded.cfg, model.cfg)
        self.assertFalse(loaded.training)
        self.assertTrue(torch.equal(loaded.z_std, model.z_std) and torch.equal(loaded.z_mean, model.z_mean))
        ctx = torch.randn(3, 1, D)
        self.assertTrue(torch.equal(loaded.predict_all(ctx)['goal'], model.eval().predict_all(ctx)['goal']))

    def test_switch_distances(self):
        label = np.array([5, 5, 5, 7, 7, 2, 2, 2, 9, 9])
        episode = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
        to, since = switch_distances(label, episode)
        #                      episode 0: 5 5 5 | 7 7 | 2      episode 1: 2 2 | 9 9
        self.assertEqual(to.tolist(), [3, 2, 1, 2, 1, -1, 2, 1, -1, -1])
        self.assertEqual(since.tolist(), [-1, -1, -1, 1, 2, 1, -1, -1, 1, 2])

    def test_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            z, g1 = write_data(tmp, np.random.default_rng(0))
            data = Data([tmp], context=3, device='cpu')
            half = Data([tmp], 3, 'cpu', fraction=.5, seed=0)
        self.assertEqual(data.train_rows.tolist(), list(range(23)))    # row 23 has a non-finite g1
        self.assertEqual(data.val_rows.tolist(), list(range(24, 32)))
        self.assertEqual((data.train_scenes, data.val_scenes, data.encoder), (2, 1, 'enc.pt'))
        ctx, t1 = data.batch(torch.tensor([12, 13, 14, 20]))
        self.assertEqual(ctx.shape, (4, 3, D))
        # earlier frames are clamped to the episode's first frame (episode 1 starts at row 12)
        zt = torch.from_numpy(z.astype(np.float32))
        self.assertTrue(torch.equal(ctx[0], zt[[12, 12, 12]]) and torch.equal(ctx[1], zt[[12, 12, 13]]))
        self.assertTrue(torch.equal(ctx[3], zt[[18, 19, 20]]))
        self.assertTrue(torch.equal(t1, torch.from_numpy(g1[[12, 13, 14, 20]].astype(np.float32))))
        self.assertEqual(data.to_switch[:12].tolist(), [4, 3, 2, 1, 4, 3, 2, 1, -1, -1, -1, -1])
        self.assertEqual((data.next_target[3], data.next_target[8]), (4, -1))
        # normalization statistics come from training rows only
        self.assertTrue(np.allclose(data.mean, z[:23].astype(np.float64).mean(0), atol=1e-4))
        # --fraction keeps whole scenes
        self.assertEqual(half.train_scenes, 1)
        self.assertEqual(half.val_rows.tolist(), list(range(24, 32)))

    def test_train_smoke_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, out = Path(tmp)/'data', Path(tmp)/'run'
            data_dir.mkdir()
            write_data(data_dir, np.random.default_rng(2))
            best, final = main(['--data', str(data_dir), '--out', str(out), '--device', 'cpu', '--width', '32',
                                '--depth', '1', '--batch', '16', '--steps', '6', '--eval-every', '3',
                                '--log-every', '2', '--context', '1'])
            for name in ('best.pt', 'final.pt', 'metrics.json', 'train.log'):
                self.assertTrue((out/name).exists(), name)
            model, info = load_subgoal_net(out/'best.pt', 'cpu')
        self.assertEqual(model.cfg.context, 1)
        self.assertEqual(info['types'], list(TYPES))
        self.assertGreater(info['gap2'], 0)
        self.assertLessEqual(set(best['by_to_switch']), {'1', '2', '3', '4-5', '6-10', '11-20', '>20', 'none'})
        self.assertEqual(final['step'], 6)
        self.assertIsNotNone(best['nn_err1_med'])
        self.assertEqual(model.predict_all(torch.zeros(2, 1, D))['goal'].shape, (2, D))


if __name__ == '__main__':
    unittest.main()
