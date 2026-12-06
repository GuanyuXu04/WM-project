"""Simplified subgoal network (subgoal_net.py) and its trainer (train_subgoal.py)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from assignment.training.subgoal.labels import POST_FAILURE, TYPES
from assignment.training.subgoal.subgoal_net import (SubgoalNet, SubgoalNetConfig, load_subgoal_net,
                                                     save_subgoal_net)
from assignment.training.subgoal.train_subgoal import Data, main, subgoal_loss, switch_distances

D = 192


def small_net(context=3, seed=0):
    torch.manual_seed(seed)
    return SubgoalNet(SubgoalNetConfig(latent_dim=D, context=context, width=32, depth=2, dropout=0.))


def randomize_heads(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for head in (model.head1, model.head2):
            head.weight.copy_(.1*torch.randn(head.weight.shape, generator=g))
            head.bias.copy_(.1*torch.randn(head.bias.shape, generator=g))


def write_format_a(path, rng):
    """subgoal-data-v1 folder with three episodes: scenes 1 and 2 (train, 12 frames each) and
    scene 3 (val, 8 frames); a new subgoal every 4 blocks; the last segment has no valid g2."""
    lengths, seeds, splits = [12, 12, 8], [1, 2, 3], ['train', 'train', 'val']
    F = sum(lengths)
    z = rng.normal(size=(F, D)).astype(np.float16)
    g1, g2 = np.zeros((F, D), np.float16), np.zeros((F, D), np.float16)
    type1, type2, box1 = np.zeros(F, np.int8), np.zeros(F, np.int8), np.zeros(F, np.int8)
    g2_valid, flags, episode = np.ones(F, bool), np.zeros(F, np.uint16), np.zeros(F, np.int32)
    episodes, start = [], 0
    for i, (n, seed, split) in enumerate(zip(lengths, seeds, splits)):
        seg = np.arange(n)//4
        targets = rng.normal(size=(seg.max()+2, D)).astype(np.float16)
        sl = slice(start, start+n)
        g1[sl], g2[sl] = targets[seg], targets[seg+1]
        type1[sl], type2[sl], box1[sl] = seg % len(TYPES), (seg+1) % len(TYPES), i
        g2_valid[start+n-4:start+n] = False
        g2[start+n-4:start+n] = np.nan            # whatever pack.py writes there must not matter
        flags[start+n//2:start+n] = 1
        episode[sl] = 100+i                       # episode ids, not list positions
        episodes.append(dict(id=100+i, scene_seed=seed, sample_seed=0, split=split,
                             condition='rule' if i else 'rule+shuffled', start=start, length=n))
        start += n
    for k, v in dict(z=z, g1=g1, g2=g2, g2_valid=g2_valid, type1=type1, type2=type2, box1=box1, flags=flags,
                     episode=episode).items():
        np.save(path/f'{k}.npy', v)
    (path/'index.json').write_text(json.dumps(dict(schema='subgoal-data-v1', encoder='enc.pt', gap2=39.6,
                                                   episodes=episodes)))
    return z, g1


def write_format_b(path, rng):
    """keyframe-latents-v1 folder with two 10-frame episodes (stride 5); keyframes at steps 10
    (pre_descend), 20 (mid_transport), 30 (pre_close) in each. Episode 1 is a val scene."""
    F = 20
    z = rng.normal(size=(F, D)).astype(np.float16)
    kf_type = np.array([0, 4, 1, 0, 4, 1], np.int8)
    kf_step = np.array([10, 20, 30, 10, 20, 30], np.int32)
    kf_episode = np.array([0, 0, 0, 1, 1, 1], np.int32)
    kf_object = np.array([2, 2, 2, 3, 3, 3], np.int8)
    kf_flags = np.array([0, 0, POST_FAILURE, 0, 0, 0], np.int8)
    kf_z = rng.normal(size=(6, D)).astype(np.float16)
    for k, v in dict(z=z, kf_type=kf_type, kf_object=kf_object, kf_flags=kf_flags, kf_episode=kf_episode,
                     kf_step=kf_step, kf_z=kf_z).items():
        np.save(path/f'{k}.npy', v)
    episodes = [dict(episode_id=f'e{i}', scene_seed=10+i, condition='nominal', gen_split=s, start=10*i, length=10)
                for i, s in enumerate(['train', 'val'])]
    (path/'index.json').write_text(json.dumps(dict(schema='keyframe-latents-v1', stride=5, episodes=episodes)))
    return kf_z


class SubgoalNetTest(unittest.TestCase):
    def test_shapes_and_untrained_net_holds(self):
        for context in (1, 3):
            model = small_net(context)
            ctx = torch.randn(5, context, D)
            out = model.predict_all(ctx)
            self.assertEqual(set(out), {'goal', 'goal2'})
            self.assertEqual(out['goal'].shape, (5, D))
            self.assertEqual(out['goal2'].shape, (5, D))
            self.assertFalse(out['goal'].requires_grad)
            # zero-initialised heads: an untrained net predicts the current latent for both subgoals
            self.assertTrue(torch.equal(out['goal'], ctx[:, -1]) and torch.equal(out['goal2'], ctx[:, -1]))
            self.assertEqual(model.cfg.context, context)

    def test_residual_parametrization(self):
        mean, std = torch.randn(D), torch.rand(D)+.5
        a, b = small_net(), small_net()
        randomize_heads(a)
        b.load_state_dict(a.state_dict())
        a.set_normalization(mean, std)                # b keeps mean 0, std 1
        x = torch.randn(4, 3, D)
        ctx_a = mean+std*x                            # the same z-scored input for both nets
        ga, ga2 = a(ctx_a)
        gb, gb2 = b(x)
        # g_k = z_now + r_k * z_std with the same residual r_k
        self.assertTrue(torch.allclose(ga-ctx_a[:, -1], (gb-x[:, -1])*std, atol=1e-5))
        self.assertTrue(torch.allclose(ga2-ctx_a[:, -1], (gb2-x[:, -1])*std, atol=1e-5))
        with torch.no_grad():                         # constant residual: bias 1 on head 1, -2 on head 2
            for head, c in ((a.head1, 1.), (a.head2, -2.)):
                head.weight.zero_()
                head.bias.fill_(c)
        ga, ga2 = a(ctx_a)
        self.assertTrue(torch.allclose(ga, ctx_a[:, -1]+std, atol=1e-5))
        self.assertTrue(torch.allclose(ga2, ctx_a[:, -1]-2*std, atol=1e-5))

    def test_g2_is_masked(self):
        model = small_net()
        randomize_heads(model)
        ctx, g1, g2 = torch.randn(6, 3, D), torch.randn(6, D), torch.randn(6, D)
        valid = torch.tensor([1., 0., 1., 0., 0., 1.])
        loss, terms = subgoal_loss(model, ctx, g1, g2, valid)
        p1, p2 = model(ctx)
        manual = ((p1-g1).square().sum(-1)+valid*(p2-g2).square().sum(-1)).mean()
        self.assertTrue(torch.allclose(loss, manual, rtol=1e-5))
        g2_changed = g2.clone()
        g2_changed[valid == 0] += 100.                # invalid g2 targets do not matter ...
        self.assertTrue(torch.allclose(subgoal_loss(model, ctx, g1, g2_changed, valid)[0], loss))
        g2_changed[valid == 1] += 1.                  # ... valid ones do
        self.assertFalse(torch.allclose(subgoal_loss(model, ctx, g1, g2_changed, valid)[0], loss))
        loss.backward()
        self.assertGreater(float(model.head1.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.head2.weight.grad.abs().sum()), 0)
        zs = (((p1-g1)/model.z_std).square().sum(-1)+valid*((p2-g2)/model.z_std).square().sum(-1)).mean()
        self.assertAlmostEqual(terms['loss_z'], float(zs), delta=1e-3*float(zs))

    def test_save_load_round_trip(self):
        model = small_net(context=1)
        randomize_heads(model)
        model.set_normalization(torch.randn(D), torch.rand(D)+.5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'net.pt'
            save_subgoal_net(path, model, dict(gap2=39.6, note='x'))
            loaded, info = load_subgoal_net(path, 'cpu')
        self.assertEqual(info, dict(gap2=39.6, note='x'))
        self.assertEqual(loaded.cfg, model.cfg)
        self.assertEqual(loaded.cfg.context, 1)
        self.assertFalse(loaded.training)
        self.assertTrue(torch.equal(loaded.z_std, model.z_std) and torch.equal(loaded.z_mean, model.z_mean))
        ctx = torch.randn(3, 1, D)
        self.assertTrue(torch.equal(loaded.predict_all(ctx)['goal2'], model.eval().predict_all(ctx)['goal2']))

    def test_switch_distances(self):
        label = np.array([5, 5, 5, 7, 7, 2, 2, 2, 9, 9])
        episode = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
        to, since = switch_distances(label, episode)
        #                      episode 0: 5 5 5 | 7 7 | 2      episode 1: 2 2 | 9 9
        self.assertEqual(to.tolist(), [3, 2, 1, 2, 1, -1, 2, 1, -1, -1])
        self.assertEqual(since.tolist(), [-1, -1, -1, 1, 2, 1, -1, -1, 1, 2])

    def test_format_a_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            z, g1 = write_format_a(tmp, np.random.default_rng(0))
            data = Data([tmp], context=3, device='cpu')
            excluded = Data([tmp], 3, 'cpu', exclude=['shuffled'])
            half = Data([tmp], 3, 'cpu', fraction=.5, seed=0)
        self.assertEqual(data.train_rows.tolist(), list(range(24)))
        self.assertEqual(data.val_rows.tolist(), list(range(24, 32)))
        self.assertEqual((data.train_scenes, data.val_scenes, data.encoder), (2, 1, 'enc.pt'))
        ctx, t1, _, valid = data.batch(torch.tensor([12, 13, 14, 20]))
        self.assertEqual(ctx.shape, (4, 3, D))
        # earlier frames are clamped to the episode's first frame (episode 1 starts at row 12)
        zt = torch.from_numpy(z.astype(np.float32))
        self.assertTrue(torch.equal(ctx[0], zt[[12, 12, 12]]) and torch.equal(ctx[1], zt[[12, 12, 13]]))
        self.assertTrue(torch.equal(ctx[3], zt[[18, 19, 20]]))
        self.assertTrue(torch.equal(t1, torch.from_numpy(g1[[12, 13, 14, 20]].astype(np.float32))))
        self.assertEqual(valid.tolist(), [1., 1., 1., 0.])
        self.assertTrue(torch.isfinite(data.g2.float()).all())   # invalid g2 rows are replaced by g1
        self.assertEqual(data.to_switch[:12].tolist(), [4, 3, 2, 1, 4, 3, 2, 1, -1, -1, -1, -1])
        self.assertEqual((data.next_target[3], data.next_target[8]), (4, -1))
        # normalization statistics come from training rows only
        self.assertTrue(np.allclose(data.mean, z[:24].astype(np.float64).mean(0), atol=1e-4))
        # --exclude by condition and --fraction by scene
        self.assertEqual(excluded.train_rows.tolist(), list(range(12, 24)))
        self.assertEqual((half.train_scenes, len(half.train_rows)), (1, 12))
        self.assertEqual(half.val_rows.tolist(), list(range(24, 32)))

    def test_format_b_loader_matches_train_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            kf_z = write_format_b(Path(tmp), np.random.default_rng(1)).astype(np.float32)
            data = Data([Path(tmp)], 1, 'cpu', drop=['mid_transport', 'mid_return'])
            keep_all = Data([Path(tmp)], 1, 'cpu')
        # frames 0-1 (steps 0, 5) -> kf 10 then kf 30; frames 2-5 (steps 10..25) -> kf 30, no g2; 6-9: none
        self.assertEqual(data.train_rows.tolist(), list(range(6)))
        self.assertEqual(data.val_rows.tolist(), list(range(10, 16)))
        g1, g2 = data.g1.float().numpy(), data.g2.float().numpy()
        self.assertTrue(np.allclose(g1[:2], kf_z[0]) and np.allclose(g2[:2], kf_z[2]))
        self.assertTrue(np.allclose(g1[2:6], kf_z[2]))
        self.assertEqual(data.g2_valid[:6].tolist(), [1, 1, 0, 0, 0, 0])
        self.assertEqual(data.type1[:6].tolist(), [0, 0, 1, 1, 1, 1])
        self.assertEqual(data.box1[0], 2)
        self.assertEqual(data.flags[:6].tolist(), [0, 0, 1, 1, 1, 1])   # post-failure flag of the target
        self.assertEqual(data.parts[0]['kept_types'], [t for t in TYPES if t not in ('mid_transport', 'mid_return')])
        self.assertTrue(np.allclose(keep_all.g1.float().numpy()[2:4], kf_z[1]))
        self.assertEqual(keep_all.type1[2], 4)

    def test_train_smoke_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir, out = Path(tmp)/'data', Path(tmp)/'run'
            data_dir.mkdir()
            write_format_a(data_dir, np.random.default_rng(2))
            best, final = main(['--data', str(data_dir), '--out', str(out), '--device', 'cpu', '--width', '32',
                                '--depth', '1', '--batch', '16', '--steps', '6', '--warmup', '2', '--eval-every',
                                '3', '--log-every', '2', '--context', '1'])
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
