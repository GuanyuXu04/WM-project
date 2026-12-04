import numpy as np

from assignment.training.subgoal.labels import (FAILED_ATTEMPT, POST_FAILURE, TYPES, episode_keyframes,
                                                frame_targets, gen_split)


def synthetic_episode():
    """Two attempts on box 0 (the first fails to lift), then a full cycle of box 1."""
    plan = [(0, 'clear', 5), (0, 'approach', 40), (0, 'descend', 50), (0, 'close', 25), (0, 'lift', 70),
            (0, 'failed_grasp', 26), (0, 'settle', 31),
            (0, 'clear', 3), (0, 'approach', 2), (0, 'descend', 40), (0, 'close', 25), (0, 'lift', 30),
            (0, 'transport', 80), (0, 'lower', 50), (0, 'release', 30), (0, 'retreat', 20), (0, 'settle', 31),
            (1, 'clear', 10), (1, 'approach', 40), (1, 'descend', 50)]
    phases = np.array([f'object_{o}/{p}' for o, p, n in plan for _ in range(n)])
    T = len(phases)
    hand = np.zeros((T+1, 3))
    pose = np.zeros((T+1, 2, 7))
    pose[:, 0, :2] = [-.17, -.15]
    pose[:, 1, :2] = [-.17, .15]
    t = 0
    for o, p, n in plan:
        if p == 'approach':  # hand travels in x by 0.3 m (only for long approaches)
            hand[t:t+n+1, 0] = hand[t, 0]+np.linspace(0, .3 if n > 5 else 0., n+1)
            hand[t+n+1:, 0] = hand[t+n, 0]
        if p == 'transport':  # box travels from source to goal
            pose[t:t+n+1, 0, 0] = np.linspace(-.17, .16, n+1)
            pose[t+n+1:, 0, :2] = [.16, -.15]
        t += n
    events = [dict(step=600, phase='recovery')]
    return phases, hand, pose, T, events


def test_keyframe_order_and_failure_flags():
    phases, hand, pose, T, events = synthetic_episode()
    keys = episode_keyframes(phases, hand, pose, T, events)
    names = [TYPES[k.type] for k in keys]
    assert names == ['mid_return', 'pre_descend', 'pre_close', 'pre_lift', 'pre_return',   # failed attempt
                     'pre_descend', 'pre_close', 'pre_lift', 'pre_transport', 'mid_transport', 'pre_lower',
                     'pre_release', 'pre_retreat', 'pre_return', 'mid_return', 'pre_descend']
    steps = [k.step for k in keys]
    assert steps == sorted(steps)
    # Failed attempt is flagged, the retry is post-failure but not failed; the retry targets the same box.
    assert all(k.flags & FAILED_ATTEMPT for k in keys[:5])
    assert not keys[0].flags & POST_FAILURE and keys[4].flags & POST_FAILURE
    assert keys[5].object == 0 and keys[5].flags == POST_FAILURE
    mid = keys[9]
    assert abs(pose[mid.step, 0, 0]-(-.17+.16)/2) < .01
    assert keys[-1].object == 1


def test_frame_targets():
    phases, hand, pose, T, events = synthetic_episode()
    keys = episode_keyframes(phases, hand, pose, T, events)
    n = T//5+1
    index, tau = frame_targets(keys, n)
    steps = np.array([k.step for k in keys])
    for k in range(n):
        if index[k] >= 0:
            assert steps[index[k]] > 5*k and (index[k] == 0 or steps[index[k]-1] <= 5*k)
            assert np.isclose(tau[k], (steps[index[k]]-5*k)/5)
        else:
            assert 5*k >= steps[-1]


def test_gen_split_is_deterministic():
    assert [gen_split(s) for s in range(200000, 200050)] == [gen_split(s) for s in range(200000, 200050)]
    assert 0 < sum(gen_split(s) == 'val' for s in range(200000, 201000)) < 200
