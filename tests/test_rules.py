"""Rule subgoaler: grasp profiles, classification on constructed privileged rows, composition.

python -m unittest tests.test_rules
"""
from dataclasses import replace
import unittest

import numpy as np

from assignment.training.subgoal.rules import (KEPT, POST_FAILURE, RECOVERY, Bands, Memory, Scene, _quat_mat,
                                               classify, closure, compose, flat_quat, predicates, rest_quat,
                                               subgoal_specs, up_axis)

N = 4
SEED = 200016


def env_and_scene():
    from cube_pick.varied_boxes import VariedBoxEnv
    env = VariedBoxEnv(seed=SEED, resolution=64)
    return env, Scene.from_env(env)


class World:
    """Constructed privileged rows: boxes upright at given centres, explicit contacts."""

    def __init__(self, scene):
        self.scene = scene
        self.size = np.array([o.size for o in scene.objects])
        self.pos = np.array([[-.17, -.15, 0], [-.17, .15, 0], [-.34, -.15, 0], [-.34, .15, 0]], float)
        self.pos[:, 2] = self.size[:, 2]/2
        self.contacts = np.zeros((N, N), np.int16)
        self.support = np.zeros((N, N), bool)
        self.hand = np.zeros(N, np.int16)
        self.force = np.zeros((N, 6))
        self.ground = np.zeros(N, np.int16)
        self.free = np.zeros(N, bool)      # True: not resting on the table (stacked or in the hand)
        self.quat = np.tile([1., 0, 0, 0], (N, 1))

    def lay(self, i, xy=None, yaw_deg=0.):
        """Box i on its side on the table (body z horizontal, rolled 90 deg about x, then yawed)."""
        c, s = np.cos(np.radians(yaw_deg)/2), np.sin(np.radians(yaw_deg)/2)
        r = np.sqrt(.5)
        self.quat[i] = (c*r, c*r, s*r, s*r)           # yaw (about z) * roll 90 (about x)
        if xy is not None:
            self.pos[i, :2] = xy
        self.pos[i, 2] = self.size[i, 1]/2
        self.free[i] = False

    def stack(self, upper, lower):
        self.pos[upper, :2] = self.pos[lower, :2]
        self.pos[upper, 2] = self.pos[lower, 2]+self.size[lower, 2]/2+self.size[upper, 2]/2
        self.contacts[upper, lower] = self.contacts[lower, upper] = 1
        self.support[lower, upper] = True
        self.free[upper] = True

    def to_zone(self, i):
        self.pos[i, :2] = self.scene.goal

    def grip(self, i, lifted_to=None):
        self.hand[i] = 6
        self.force[i, :3] = 1.     # thumb, index, middle press the box
        if lifted_to is not None:
            self.pos[i, 2] = lifted_to
            self.free[i] = True

    def release(self, i):
        self.hand[i] = 0
        self.force[i] = 0

    def row(self):
        pose = np.zeros((N, 7))
        pose[:, :3] = self.pos
        pose[:, 3:] = self.quat
        ext = np.stack([np.abs(_quat_mat(q))@(sz/2) for q, sz in zip(self.quat, self.size)])
        bounds = np.stack([self.pos-ext, self.pos+ext], 1)
        on_table = ~self.free & (self.ground == 0)
        return dict(object_pose=pose, object_velocity=np.zeros((N, 6)), object_bounds=bounds,
                    object_contacts=self.contacts.copy(), object_table_contacts=on_table.astype(np.int16),
                    object_ground_contacts=self.ground.copy(), object_hand_contacts=self.hand.copy(),
                    object_hand_normal_force=self.force.copy(), object_support=self.support.copy(),
                    object_table_support=on_table.copy())

    def rows(self, n=31):
        r = self.row()
        return [r]*n


def qpos_with(scene, wrist, fingers=None):
    q = np.zeros(53)
    q[scene.qids[:3]] = wrist
    q[scene.qids[3:]] = scene.profiles[0]['open'] if fingers is None else fingers
    return q


HIGH = np.array([-.30, 0., .40])      # wrist far above everything


class GraspProfile(unittest.TestCase):
    def test_matches_varied_box_controller_for_all_box_specs(self):
        from cube_pick.mixed_stacking import ObjectSpec
        from cube_pick.varied_boxes import VariedBoxController, VariedBoxEnv
        from assignment.training.subgoal.grasp_postures import grasp_profile
        env = VariedBoxEnv(seed=SEED, resolution=64)
        base = env.config
        try:
            for edge in (.050, .055, .060):
                for height in (.055, .085):
                    for material in ('blue', 'orange', 'purple'):
                        spec = ObjectSpec('cube' if edge == height else 'cuboid', (edge, edge, height), material,
                                          base.objects[0].xy)
                        env.config = replace(base, objects=[spec]+list(base.objects[1:]))
                        ctrl = VariedBoxController(env)
                        ctrl.cursor = ctrl.order.index(0)
                        ctrl.select(env)
                        got = grasp_profile(env, 0)
                        for key, ref in (('center', ctrl.center), ('open', ctrl.open), ('closed', ctrl.closed)):
                            np.testing.assert_allclose(got[key], ref, atol=1e-12, err_msg=f'{edge} {height} {material} {key}')
        finally:
            env.config = base
            env.close()


class Classify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env, cls.scene = env_and_scene()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def decide(self, world, wrist=HIGH, fingers=None, memory=None):
        memory = memory if memory is not None else Memory()
        return classify(world.rows(), qpos_with(self.scene, wrist, fingers), self.scene, memory)[0], memory

    def test_order_is_short_then_heavy(self):
        objs = self.scene.objects
        self.assertEqual(self.scene.order, sorted(range(N), key=lambda i: (objs[i].size[2], -objs[i].mass)))
        d, _ = self.decide(World(self.scene))
        self.assertEqual((d.type1, d.box1), ('pre_descend', self.scene.order[0]))
        self.assertEqual((d.type2, d.box2, d.valid2), ('pre_close', self.scene.order[0], True))

    def test_approach_phases_from_hand_position(self):
        w, b = World(self.scene), self.scene.order[0]
        p = w.pos[b]
        above = np.r_[p[:2], self.scene.clearance(b, 0.)]-self.scene.offset(b)
        self.assertEqual(self.decide(w, above)[0].type1, 'pre_close')
        at_grasp = p-self.scene.box_offset(b, 'pre_close')
        self.assertEqual(self.decide(w, at_grasp)[0].type1, 'pre_lift')

    def test_carry_phases_and_no_release_before_support(self):
        w, s = World(self.scene), self.scene
        a, b = s.order[0], s.order[1]
        w.to_zone(a)
        clearance = s.clearance(b, w.size[a, 2])
        w.grip(b, lifted_to=w.pos[b, 2]+.03)
        self.assertEqual(self.decide(w)[0].type1, 'pre_transport')
        w.pos[b, 2] = clearance
        self.assertEqual(self.decide(w)[0].type1, 'pre_lower')
        w.pos[b, :2] = w.pos[a, :2]+.005
        w.pos[b, 2] = w.size[a, 2]+w.size[b, 2]/2+.02       # hovering 2 cm above the base: not touching
        d, _ = self.decide(w)
        self.assertEqual((d.type1, d.type2), ('pre_release', 'pre_retreat'))
        w.stack(b, a)                                         # now resting on it, still gripped
        self.assertEqual(self.decide(w)[0].type1, 'pre_retreat')

    def test_drop_is_detected_and_box_regrasped(self):
        w, s = World(self.scene), self.scene
        b = s.order[0]
        memory = Memory()
        w.grip(b, lifted_to=s.clearance(b, 0.))
        w.pos[b, :2] = (0., -.05)
        for _ in range(2):
            d, memory = self.decide(w, memory=memory)
        self.assertEqual(d.type1, 'pre_lower')
        w.release(b)                                           # slips out and lands on the table
        w.free[b] = False
        w.pos[b, 2] = w.size[b, 2]/2
        d1, memory = self.decide(w, memory=memory)
        self.assertIn('drop', [e['event'] for e in d1.events])
        self.assertEqual(d1.type1, 'pre_lower')                # backward transitions wait one more block
        d2, memory = self.decide(w, memory=memory)
        self.assertEqual((d2.type1, d2.box1), ('pre_descend', b))
        self.assertTrue(d2.flags & POST_FAILURE and d2.flags & RECOVERY)

    def test_collapse_reorders_and_ground_box_is_skipped(self):
        w, s = World(self.scene), self.scene
        a, b, c, d_ = s.order
        w.to_zone(a)
        w.stack(b, a)
        memory = Memory()
        d, memory = self.decide(w, memory=memory)
        self.assertEqual((d.type1, d.box1), ('pre_descend', c))
        # b falls off the tower onto the table next to it
        w.contacts[:] = 0
        w.support[:] = False
        w.free[b] = False
        w.pos[b] = (w.pos[a, 0]+.12, w.pos[a, 1], w.size[b, 2]/2)
        w.ground[c] = 1                                        # and c is on the ground
        d, memory = self.decide(w, memory=memory)
        self.assertIn('collapse', [e['event'] for e in d.events])
        self.assertIn('lost', [e['event'] for e in d.events])
        d, memory = self.decide(w, memory=memory)
        self.assertEqual((d.type1, d.box1), ('pre_descend', b))
        # with b back on the tower the next box is d_, never the grounded c
        w.stack(b, a)
        for _ in range(2):
            d, memory = self.decide(w, memory=memory)
        self.assertEqual((d.type1, d.box1), ('pre_descend', d_))

    def test_misplaced_box_is_regrasped_after_settling(self):
        w, s = World(self.scene), self.scene
        a, b = s.order[0], s.order[1]
        w.to_zone(a)
        w.stack(b, a)
        w.support[a, b] = False                                # resting crooked: contact without upward support
        w.pos[b, :2] += .02
        rows = [dict(w.row(), object_hand_contacts=np.eye(N, dtype=np.int16)[b]*3)]*10 + [w.row()]*21
        memory = Memory()
        d, _ = classify(rows[:15], qpos_with(s, HIGH), s, memory)
        self.assertNotEqual(d.box1, b)                         # pending: hand left it < 20 steps ago
        d, _ = classify(rows, qpos_with(s, HIGH), s, memory)
        self.assertIn('misplaced', [e['event'] for e in d.events])
        d, _ = classify(rows, qpos_with(s, HIGH), s, memory)
        self.assertEqual((d.type1, d.box1), ('pre_descend', b))

    def test_done_when_all_placed(self):
        w, s = World(self.scene), self.scene
        o = s.order
        w.to_zone(o[0])
        w.stack(o[1], o[0])
        w.stack(o[2], o[1])
        w.stack(o[3], o[2])
        d, _ = self.decide(w)
        self.assertEqual((d.type1, d.box1, d.valid2), ('pre_return', o[3], False))
        self.assertEqual(d.rule, 'done')

    def test_backward_transition_needs_two_blocks(self):
        w, s = World(self.scene), self.scene
        b = s.order[0]
        memory = Memory()
        at_grasp = w.pos[b]-s.box_offset(b, 'pre_close')
        self.assertEqual(self.decide(w, at_grasp, memory=memory)[0].type1, 'pre_lift')
        self.assertEqual(self.decide(w, HIGH, memory=memory)[0].type1, 'pre_lift')
        self.assertEqual(self.decide(w, HIGH, memory=memory)[0].type1, 'pre_descend')

    def tall_and_rest(self):
        """(tall box of the scene, the other boxes in order)."""
        s = self.scene
        tall = [b for b in s.order if s.objects[b].size[2] > .07]
        return tall[-1], [b for b in s.order if b != tall[-1]]

    def test_tipped_box_on_table_is_regrasped_after_upright_boxes(self):
        w, s = World(self.scene), self.scene
        t, rest = self.tall_and_rest()
        memory = Memory()
        d, memory = self.decide(w, memory=memory)
        w.lay(t, xy=(.0, -.10))                                           # knocked over
        d, memory = self.decide(w, memory=memory)
        self.assertEqual((d.type1, d.box1), ('pre_descend', rest[0]))     # upright boxes first
        self.assertIn('tipped', [e['event'] for e in d.events])
        self.assertNotIn('lost', [e['event'] for e in d.events])
        w.to_zone(rest[0])
        w.stack(rest[1], rest[0])
        w.stack(rest[2], rest[1])
        for _ in range(2):
            d, memory = self.decide(w, memory=memory)
        self.assertEqual((d.type1, d.box1, d.rule), ('pre_descend', t, 'approach'))
        self.assertEqual((d.type2, d.box2), ('pre_close', t))
        self.assertTrue(d.flags & POST_FAILURE)

    def test_tipped_box_touching_the_tower_or_with_retry_off_is_lost(self):
        s = self.scene
        t, rest = self.tall_and_rest()
        for touching, bands in ((True, None), (False, Bands.from_dict({'retry_tipped': False}))):
            scene = Scene(**{**vars(s), 'bands': bands or Bands()})
            w = World(scene)
            w.to_zone(rest[0])
            w.stack(rest[1], rest[0])
            w.stack(rest[2], rest[1])
            w.lay(t, xy=w.pos[rest[0], :2]+(.0, .09) if touching else (.0, -.10))
            if touching:
                w.contacts[t, rest[0]] = w.contacts[rest[0], t] = 1
            d, _ = classify(w.rows(), qpos_with(scene, HIGH), scene, Memory())
            self.assertEqual((d.type1, d.rule), ('pre_return', 'done'), f'touching={touching}')

    def test_lying_box_is_grasped_and_placed_on_its_side(self):
        from assignment.training.subgoal.grasp_postures import DEFAULT_PATH, Postures
        if not DEFAULT_PATH.exists():
            self.skipTest(f'{DEFAULT_PATH} missing (R0)')
        s = Scene(**{**vars(self.scene), 'postures': Postures.load(DEFAULT_PATH)})
        w = World(s)
        t, rest = self.tall_and_rest()
        side = float(s.objects[t].size[1])
        w.lay(t, xy=(.0, -.10), yaw_deg=30.)
        w.to_zone(rest[0])
        w.stack(rest[1], rest[0])
        w.stack(rest[2], rest[1])
        top = w.pos[rest[2], 2]+w.size[rest[2], 2]/2
        d, state = classify(w.rows(), qpos_with(s, HIGH), s, Memory())
        self.assertAlmostEqual(state.height[t], side)
        self.assertAlmostEqual(state.height[rest[0]], s.objects[rest[0]].size[2])
        g1 = subgoal_specs(d, state, s)[0]
        self.assertAlmostEqual(g1.wrist[2], s.clearance(t, top, side)-s.offset(t)[2])
        # grasp pose from the posture of a box of its side length, not of the upright tall box
        at_grasp = w.pos[t]-s.box_offset(t, 'pre_close', side)
        self.assertGreater(abs(s.box_offset(t, 'pre_close')[2]-s.box_offset(t, 'pre_close', side)[2]), .005)
        self.assertEqual(classify(w.rows(), qpos_with(s, at_grasp), s, Memory())[0].type1, 'pre_lift')
        # carried over the tower top, it is released lying on its side, side/2 above the top
        w.grip(t, lifted_to=top+side/2+.02)
        w.pos[t, :2] = w.pos[rest[2], :2]
        d, state = classify(w.rows(), qpos_with(s, HIGH), s, Memory())
        self.assertEqual((d.type1, d.box1), ('pre_release', t))
        (box, target, quat), = subgoal_specs(d, state, s)[0].moves
        self.assertAlmostEqual(target[2], top+side/2)
        self.assertEqual(up_axis(quat), up_axis(w.quat[t]))
        self.assertAlmostEqual(abs(_quat_mat(quat)[2, up_axis(quat)]), 1., places=9)

    def test_types_are_the_kept_labels(self):
        from assignment.training.subgoal.labels import TYPES
        self.assertEqual(len(KEPT), 8)
        self.assertTrue(set(KEPT) <= set(TYPES))
        self.assertNotIn('mid_transport', KEPT)


class Variants(unittest.TestCase):
    """Bands.order (next box without mass) and Bands.design 'pp4' / 'pp2' (pick-and-place keyframes)."""

    @classmethod
    def setUpClass(cls):
        cls.env, cls.scene = env_and_scene()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def with_bands(self, **kw):
        return replace(self.scene, bands=Bands(**kw))

    def decide(self, scene, world, wrist=HIGH, fingers=None, memory=None):
        memory = memory if memory is not None else Memory()
        d, state = classify(world.rows(), qpos_with(scene, wrist, fingers), scene, memory)
        return d, memory, state

    def wrist_over(self, scene, xy, b, z=.40):
        """Wrist with box b's grasp point at xy (and wrist height z)."""
        return np.r_[np.asarray(xy, float)-scene.offset(b)[:2], z]

    def test_defaults_are_rules_v2_and_bad_values_fail(self):
        self.assertEqual((Bands().order, Bands().design), ('controller', 'kf8'))
        with self.assertRaises(ValueError):
            Bands(order='mass')
        with self.assertRaises(ValueError):
            Bands.from_dict({'design': 'pp3'})

    def test_nearest_order_and_tie_to_smaller_y(self):
        s = self.with_bands(order='nearest')
        w = World(s)
        d, _, _ = self.decide(s, w, self.wrist_over(s, w.pos[3, :2], 3))
        self.assertEqual((d.type1, d.box1), ('pre_descend', 3))
        d, _, _ = self.decide(s, w, self.wrist_over(s, (.16, 0.), 0))       # at the tower: boxes 0 and 1 tie
        self.assertEqual(d.box1, 0)
        d, _, _ = self.decide(s, w, self.wrist_over(s, (.16, .10), 0))      # 8 cm nearer to box 1: no tie
        self.assertEqual(d.box1, 1)

    def test_short_nearest_prefers_short_boxes(self):
        s = self.with_bands(order='short_nearest')
        w = World(s)
        short = [i for i in range(N) if w.size[i, 2] < .07]
        tall = [i for i in range(N) if i not in short]
        d, _, _ = self.decide(s, w, self.wrist_over(s, w.pos[tall[0], :2], tall[0]))
        self.assertIn(d.box1, short)

    def test_pp4_cycle_switches_where_keyframes_are_reached(self):
        s = self.with_bands(order='nearest', design='pp4')
        w, b, memory = World(s), 0, Memory()
        p = w.pos[b].copy()
        clearance = s.clearance(b, 0.)
        d, memory, _ = self.decide(s, w, self.wrist_over(s, p[:2], b), memory=memory)
        self.assertEqual((d.type1, d.box1, d.rule), ('pre_descend', b, 'approach'))
        self.assertEqual(d.type2, 'pre_transport')
        at_clear = self.wrist_over(s, p[:2], b, clearance-s.offset(b)[2])
        d, memory, _ = self.decide(s, w, at_clear, memory=memory)
        self.assertEqual((d.type1, d.box1), ('pre_transport', b))
        w.grip(b, lifted_to=p[2]+.01)                                         # gripped, 1 cm up: keep lifting
        d, memory, _ = self.decide(s, w, at_clear, memory=memory)
        self.assertEqual((d.type1, d.box1), ('pre_transport', b))
        w.pos[b, 2] = p[2]+s.bands.lift_kf                                    # grasp keyframe reached: carry
        d, memory, _ = self.decide(s, w, at_clear, memory=memory)
        self.assertEqual((d.type1, d.box1, d.type2), ('pre_lower', b, 'pre_return'))
        w.pos[b, :2] = s.goal                                                 # over the zone: place keyframe
        d, memory, _ = self.decide(s, w, at_clear, memory=memory)
        self.assertEqual((d.type1, d.box1), ('pre_return', b))
        w.pos[b, 2] = p[2]                                                    # set down, still gripped
        w.free[b] = False
        d, memory, _ = self.decide(s, w, at_clear, memory=memory)
        self.assertEqual((d.type1, d.box1, d.rule), ('pre_return', b, 'placing'))
        w.release(b)                                                          # let go, hand still low
        release = w.pos[b]-s.box_offset(b, 'pre_retreat')
        d, memory, _ = self.decide(s, w, release, memory=memory)
        self.assertEqual((d.type1, d.box1, d.rule), ('pre_return', b, 'raise'))
        raised = release+np.r_[0., 0., s.bands.raise_kf]                     # place keyframe reached
        d, memory, _ = self.decide(s, w, raised, memory=memory)
        self.assertEqual(d.type1, 'pre_descend')
        self.assertNotEqual(d.box1, b)

    def test_pp2_has_only_grasp_and_place(self):
        s = self.with_bands(order='nearest', design='pp2')
        w, b = World(s), 2
        d, memory, _ = self.decide(s, w, self.wrist_over(s, w.pos[b, :2], b))
        self.assertEqual((d.type1, d.box1, d.type2), ('pre_transport', b, 'pre_return'))
        w.grip(b, lifted_to=w.pos[b, 2]+s.bands.lift_kf)
        d, memory, _ = self.decide(s, w, self.wrist_over(s, w.pos[b, :2], b), memory=memory)
        self.assertEqual((d.type1, d.box1), ('pre_return', b))

    def test_pp_keyframe_targets(self):
        s = self.with_bands(order='nearest', design='pp4')
        w, b = World(s), 1
        d, _, state = self.decide(s, w, self.wrist_over(s, w.pos[b, :2], b, s.clearance(b, 0.)-s.offset(b)[2]))
        g1, g2 = subgoal_specs(d, state, s)
        self.assertEqual((g1.type, g1.box), ('pre_transport', b))
        (mb, pos, _), = g1.moves
        self.assertEqual(mb, b)
        np.testing.assert_allclose(pos, np.r_[w.pos[b, :2], w.size[b, 2]/2+s.bands.lift_kf], atol=1e-9)
        w.grip(b, lifted_to=w.size[b, 2]/2+.05)
        w.pos[b, :2] = s.goal
        d, _, state = self.decide(s, w, HIGH)
        g1, _ = subgoal_specs(d, state, s)
        self.assertEqual((g1.type, g1.box), ('pre_return', b))
        (mb, pos, _), = g1.moves
        np.testing.assert_allclose(pos, np.r_[s.goal, w.size[b, 2]/2], atol=1e-9)       # on the (empty) zone
        np.testing.assert_allclose(g1.wrist, pos-s.box_offset(b, 'pre_retreat')+np.r_[0, 0, s.bands.raise_kf],
                                   atol=1e-9)
        np.testing.assert_allclose(g1.fingers, s.fingers(b, 'pre_retreat'))


class SwitchingV3(unittest.TestCase):
    """Bands.switching 'v3': each kf8 switch fires once its keyframe is reached (geometry, finger closure);
    every case below is a fixed point or a contact test under v2."""

    @classmethod
    def setUpClass(cls):
        cls.env, cls.scene = env_and_scene()
        cls.v3 = replace(cls.scene, bands=Bands(switching='v3'))

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def decide(self, scene, world, wrist=HIGH, fingers=None):
        return classify(world.rows(), qpos_with(scene, wrist, fingers), scene, Memory())[0]

    def fingers_at(self, scene, b, c):
        """Finger qpos at closure c for box b (flexion joints interpolated, the rest at the open profile)."""
        o = np.asarray(scene.profiles[b]['open'], float)
        cl = np.asarray(scene.fingers(b, 'pre_lift'), float)
        f = scene.finger_flex
        out = o.copy()
        out[f] = o[f]+c*(cl[f]-o[f])
        return out

    def test_defaults_and_closure_scale(self):
        self.assertEqual(Bands().switching, 'v2')
        with self.assertRaises(ValueError):
            Bands(switching='v4')
        w, b = World(self.v3), self.v3.order[0]
        for c in (0., .5, 1.):
            q = qpos_with(self.v3, HIGH, self.fingers_at(self.v3, b, c))
            state = predicates(w.rows(), q, self.v3)
            self.assertAlmostEqual(closure(state, self.v3, b), c, places=6)

    def test_grasp_pose_band_is_looser(self):
        w, b = World(self.v3), self.v3.order[0]
        at = w.pos[b]-self.v3.box_offset(b, 'pre_close')+np.r_[.01, 0, 0]      # 1 cm off the grasp pose
        self.assertEqual(self.decide(self.scene, w, at).type1, 'pre_close')
        self.assertEqual(self.decide(self.v3, w, at).type1, 'pre_lift')

    def test_closed_at_the_grasp_pose_lifts_without_a_contact_grip(self):
        w, b = World(self.v3), self.v3.order[0]
        at = w.pos[b]-self.v3.box_offset(b, 'pre_close')
        closed = self.fingers_at(self.v3, b, 1.)
        self.assertEqual(self.decide(self.scene, w, at, closed).type1, 'pre_lift')        # v2: waits for grip
        d = self.decide(self.v3, w, at, closed)
        self.assertEqual((d.type1, d.box1, d.rule), ('pre_transport', b, 'closed'))
        self.assertEqual(self.decide(self.v3, w, at, self.fingers_at(self.v3, b, .5)).type1, 'pre_lift')

    def test_closed_beside_the_box_reopens(self):
        w, b = World(self.v3), self.v3.order[0]
        off = w.pos[b]-self.v3.box_offset(b, 'pre_close')+np.r_[0, 0, .022]      # 2.2 cm above the grasp pose
        d = self.decide(self.v3, w, off, self.fingers_at(self.v3, b, 1.))
        self.assertEqual((d.type1, d.rule), ('pre_close', 'reopen'))

    def test_set_down_releases_before_the_support_contact(self):
        s, w = self.v3, World(self.v3)
        a, b = s.order[0], s.order[1]
        w.to_zone(a)
        w.grip(b, lifted_to=w.size[a, 2]+w.size[b, 2]/2+.004)                      # 4 mm above the base, held
        w.pos[b, :2] = w.pos[a, :2]+.005
        self.assertEqual(self.decide(self.scene, w).type1, 'pre_release')
        d = self.decide(s, w, fingers=self.fingers_at(s, b, 1.))
        self.assertEqual((d.type1, d.box1, d.rule), ('pre_retreat', b, 'set_down'))

    def test_half_open_hand_on_the_tower_counts_as_released(self):
        s, w = self.v3, World(self.v3)
        a, b = s.order[0], s.order[1]
        w.to_zone(a)
        w.stack(b, a)
        w.grip(b)                                                                  # still touching it
        half = self.fingers_at(s, b, .4)
        self.assertEqual(self.decide(self.scene, w, fingers=half).type1, 'pre_retreat')   # v2: waits for open
        d = self.decide(s, w, fingers=half)
        self.assertEqual((d.type1, d.box1), ('pre_return', b))
        self.assertEqual(self.decide(s, w, fingers=self.fingers_at(s, b, .8)).type1, 'pre_retreat')


class SwitchingV31(unittest.TestCase):
    """Bands.switching 'v3.1': v3 plus latent progress (reached / converged advance with a latch, a watchdog
    back-off, the settled gripped lift). d is fed as RuleSubgoaler.progress does, one block late."""

    @classmethod
    def setUpClass(cls):
        cls.env, cls.scene = env_and_scene()
        cls.s = replace(cls.scene, bands=Bands(switching='v3.1'))

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def step(self, world, memory, d=None, wrist=HIGH, fingers=None):
        memory.reach_d = d
        return classify(world.rows(), qpos_with(self.s, wrist, fingers), self.s, memory)[0]

    def fingers_at(self, b, c):
        o = np.asarray(self.s.profiles[b]['open'], float)
        cl = np.asarray(self.s.fingers(b, 'pre_lift'), float)
        out = o.copy()
        f = self.s.finger_flex
        out[f] = o[f]+c*(cl[f]-o[f])
        return out

    def test_reached_advances_and_latches_until_the_state_test_catches_up(self):
        w, m = World(self.s), Memory()
        b = self.s.order[0]
        self.assertEqual(self.step(w, m).type1, 'pre_descend')
        self.assertEqual(self.step(w, m, d=.5).type1, 'pre_descend')            # far: no advance
        d = self.step(w, m, d=.01)                                               # reached
        self.assertEqual((d.type1, d.box1), ('pre_close', b))
        self.assertTrue(d.rule.endswith(':reached'))
        d = self.step(w, m, d=.6)                                                # state test still one behind
        self.assertEqual((d.type1, d.rule.split(':')[-1]), ('pre_close', 'latched'))
        above = np.r_[w.pos[b, :2], self.s.clearance(b, 0.)]-self.s.offset(b)     # state test catches up
        d = self.step(w, m, d=.3, wrist=above)
        self.assertEqual(d.type1, 'pre_close')
        self.assertIsNone(m.latch)

    def test_converged_advances_but_far_and_stuck_backs_off(self):
        w, m = World(self.s), Memory()
        b = self.s.order[0]
        self.step(w, m)
        out = [self.step(w, m, d=.10) for _ in range(5)]                           # no progress, close enough
        self.assertEqual(out[-1].type1, 'pre_close')
        self.assertTrue(any(o.rule.endswith(':converged') for o in out))
        w2, m2 = World(self.s), Memory()
        at = w2.pos[b]-self.s.box_offset(b, 'pre_close')                           # at the grasp pose, open
        out = [self.step(w2, m2, d=None if i == 0 else .4, wrist=at) for i in range(18)]
        self.assertEqual(out[0].type1, 'pre_lift')
        backs = [o for o in out if o.rule.endswith(':backoff')]
        self.assertTrue(backs and backs[0].type1 == 'pre_close')
        o = self.step(w2, m2, d=.4, wrist=at)                                      # held against pre_lift
        self.assertEqual(o.type1, 'pre_close')
        o = self.step(w2, m2, d=.01, wrist=at)                                     # back-off target reached
        self.assertEqual(o.type1, 'pre_lift')

    def test_gripped_box_lifts_once_the_fingers_settle(self):
        w = World(self.s)
        b = self.s.order[0]
        w.grip(b)                                                                  # gripped, resting on the table
        at = w.pos[b]-self.s.box_offset(b, 'pre_close')
        f = self.fingers_at(b, .6)
        m = Memory()
        self.assertEqual(self.step(w, m, wrist=at, fingers=f).type1, 'pre_lift')
        d = self.step(w, m, d=0., wrist=at, fingers=f)                             # same fingers: settled
        self.assertEqual((d.type1, d.rule), ('pre_transport', 'settled'))
        v3 = replace(self.scene, bands=Bands(switching='v3'))
        m3 = Memory()
        for _ in range(3):
            r = classify(w.rows(), qpos_with(v3, at, f), v3, m3)[0]
        self.assertEqual(r.type1, 'pre_lift')                                      # v3: stuck below 0.85

    def test_release_only_on_converged(self):
        s, w = self.s, World(self.s)
        a, b = s.order[0], s.order[1]
        w.to_zone(a)
        w.grip(b, lifted_to=w.size[a, 2]+w.size[b, 2]/2+.03)                       # 3 cm above the base, over it
        w.pos[b, :2] = w.pos[a, :2]
        m = Memory()
        f = self.fingers_at(b, 1.)
        self.assertEqual(self.step(w, m, fingers=f).type1, 'pre_release')
        self.assertEqual(self.step(w, m, d=.01, fingers=f).type1, 'pre_release')  # reached does not release
        out = [self.step(w, m, d=.01, fingers=f) for _ in range(4)]               # converged does
        self.assertEqual(out[-1].type1, 'pre_retreat')


class RestQuat(unittest.TestCase):
    def test_snaps_the_most_vertical_axis_by_the_smallest_rotation(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            R, k = _quat_mat(q), up_axis(q)
            out = rest_quat(q)
            self.assertAlmostEqual(np.linalg.norm(out), 1.)
            M = _quat_mat(out)
            self.assertEqual(up_axis(out), k)
            self.assertAlmostEqual(abs(M[2, k]), 1., places=9)
            if k == 2:
                np.testing.assert_allclose(out, flat_quat(q))
            else:   # tilt removed only: the rotation angle equals the axis' angle to vertical
                angle = np.degrees(np.arccos(np.clip((np.trace(M@R.T)-1)/2, -1, 1)))
                self.assertAlmostEqual(angle, np.degrees(np.arccos(abs(R[2, k]))), places=6)


class Compose(unittest.TestCase):
    def test_no_edit_reproduces_kinematics_and_live_state_is_untouched(self):
        import mujoco
        env, scene = env_and_scene()
        try:
            for _ in range(5):
                env.step(np.zeros(25, np.float32))
            live_qpos, live_xpos = env.data.qpos.copy(), env.data.xpos.copy()
            scratch = mujoco.MjData(env.model)
            compose(scratch, env.model, env.data, None, scene)
            np.testing.assert_array_equal(scratch.xpos, env.data.xpos)
            np.testing.assert_array_equal(scratch.geom_xpos, env.data.geom_xpos)
            w = World(scene)
            w.grip(scene.order[0], lifted_to=.15)
            rows = [dict(env.history[-1], **{k: v for k, v in w.row().items()})]*31
            d, state = classify(rows, env.data.qpos, scene, Memory())
            spec = subgoal_specs(d, state, scene)[0]
            compose(scratch, env.model, env.data, spec, scene)
            np.testing.assert_allclose(scratch.qpos[scene.qids[:3]], spec.wrist)
            for b, pos, quat in spec.moves:
                q = scene.object_qids[b]
                np.testing.assert_allclose(scratch.qpos[q:q+3], pos)
            np.testing.assert_array_equal(env.data.qpos, live_qpos)
            np.testing.assert_array_equal(env.data.xpos, live_xpos)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
