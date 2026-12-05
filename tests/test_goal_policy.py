"""Goal-conditioned policy, failure injection at any placement, and clean-label masking."""
import unittest

import numpy as np
import torch

from assignment.training.data.collect import parse_condition
from assignment.training.data.scripted import resolve_target
from assignment.training.subgoal.policy_targets import intervened_window
from assignment.training.training.policy import DFPolicy, PolicyConfig


def small(goal_dim):
    torch.manual_seed(0)
    m = DFPolicy(PolicyConfig(latent_dim=8, action_dim=6, context=1, horizon=4, dim=32, depth=2, heads=2,
                              mlp=64, goal_dim=goal_dim)).eval()
    with torch.no_grad():   # AdaLN-zero makes a fresh network output exactly 0; use random weights
        for prm in m.parameters():
            prm.normal_(0, .2)
    return m


class GoalPolicy(unittest.TestCase):
    def test_unconditioned_model_has_no_goal_parameters(self):
        names = [n for n, _ in small(0).named_parameters()]
        self.assertFalse(any(n.startswith('goal') for n in names))
        cfg = {k: v for k, v in PolicyConfig().__dict__.items() if k != 'goal_dim'}   # an old checkpoint config
        self.assertEqual(PolicyConfig(**{'goal_dim': 0, **cfg}).goal_dim, 0)

    def test_dropped_goal_equals_no_goal(self):
        m = small(8)
        z, x, t, g = torch.randn(3, 1, 8), torch.randn(3, 4, 6), torch.rand(3, 4), torch.randn(3, 8)
        with torch.no_grad():
            none = m(z, x, t)
            dropped = m(z, x, t, g, torch.zeros(3, dtype=torch.bool))
            kept = m(z, x, t, g, torch.ones(3, dtype=torch.bool))
        torch.testing.assert_close(none, dropped, rtol=0, atol=0)
        self.assertFalse(torch.allclose(none, kept))

    def test_guidance_one_is_plain_conditional(self):
        m = small(8)
        z, x, t, g = torch.randn(2, 1, 8), torch.randn(2, 4, 6), torch.rand(2, 4), torch.randn(2, 8)
        with torch.no_grad():
            torch.testing.assert_close(m.velocity(z, x, t, g, 1.), m(z, x, t, g))
            v2 = m.velocity(z, x, t, g, 2.)
            torch.testing.assert_close(v2, 2*m(z, x, t, g)-m(z, x, t), rtol=1e-5, atol=1e-5)


class FailureInjection(unittest.TestCase):
    def test_condition_target_syntax(self):
        _, policy, _ = parse_condition('nominal@weak_grip:3+recover')
        self.assertEqual((policy['mode'], policy['target_placement'], policy['recovery']), ('weak_grip', 3, True))
        _, policy, _ = parse_condition('nominal@offset:any+recover')
        self.assertEqual(policy['target_placement'], 'any')
        _, policy, _ = parse_condition('nominal@early_release+recover')
        self.assertNotIn('target_placement', policy)          # default: placement 2, as before
        with self.assertRaises(ValueError):
            parse_condition('nominal@offset:x+recover')

    def test_any_target_is_deterministic_and_in_range(self):
        draws = [resolve_target('any', 7, s) for s in range(200)]
        self.assertEqual(draws, [resolve_target('any', 7, s) for s in range(200)])
        self.assertEqual(set(draws), {1, 2, 3, 4})
        self.assertEqual(resolve_target(None, 7, 0), 2)

    def test_masked_window_is_the_intervened_attempt(self):
        plan = [('clear', 10), ('approach', 20), ('descend', 20), ('close', 25), ('lift', 30), ('settle', 31),
                ('clear', 5), ('approach', 20), ('descend', 20), ('close', 25), ('lift', 60), ('failed_grasp', 20),
                ('settle', 31), ('clear', 5), ('approach', 20)]
        phases = np.array([f'object_0/{p}' for p, n in plan for _ in range(n)])
        start2 = sum(n for _, n in plan[:6])
        start3 = sum(n for _, n in plan[:13])
        meta = dict(intervention_step=start2+50, policy_parameters=dict(mode='weak_grip', sweep=None))
        self.assertEqual(intervened_window(meta, phases, len(phases)), (start2, start3))
        self.assertIsNone(intervened_window(dict(intervention_step=3, policy_parameters=dict(mode='shuffled_order')),
                                            phases, len(phases)))
        self.assertIsNone(intervened_window(dict(intervention_step=None, policy_parameters=dict(mode='nominal')),
                                            phases, len(phases)))


if __name__ == '__main__':
    unittest.main()
