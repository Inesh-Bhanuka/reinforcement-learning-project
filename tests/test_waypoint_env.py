"""WaypointEnv: course sampling, waypoint advance rules and rewards."""

import numpy as np
import pybullet as p
from gymnasium.utils.env_checker import check_env

from quadrl.envs import HoverEnv, WaypointEnv
from quadrl.rollout import run_episode


def _teleport(env, pos):
    p.resetBasePositionAndOrientation(env.DRONE_IDS[0], list(pos), [0, 0, 0, 1], physicsClientId=env.CLIENT)
    p.resetBaseVelocity(env.DRONE_IDS[0], [0, 0, 0], [0, 0, 0], physicsClientId=env.CLIENT)
    env._updateAndStoreKinematicInformation()


def test_env_passes_gymnasium_checks():
    env = WaypointEnv()
    check_env(env, skip_render_check=True)
    env.close()


def test_obs_shape_matches_hover():
    hover, wp = HoverEnv(), WaypointEnv()
    assert wp.observation_space.shape == hover.observation_space.shape == (1, 72)
    assert wp.action_space.shape == hover.action_space.shape
    obs, _ = wp.reset(seed=0)
    assert obs.shape == (1, 72)
    # Target-relative, pointing at the first waypoint.
    pos = wp._getDroneStateVector(0)[0:3]
    np.testing.assert_allclose(obs[0, 0:3], pos - wp.waypoints[0], atol=1e-5)
    hover.close()
    wp.close()


def test_waypoints_reproducible_and_in_box():
    env = WaypointEnv()
    env.reset(seed=7)
    w1, s1 = env.waypoints.copy(), env.INIT_XYZS.copy()
    env.reset(seed=8)
    assert not np.allclose(env.waypoints[0], w1[0])
    env.reset(seed=7)
    np.testing.assert_allclose(env.waypoints, w1)
    np.testing.assert_allclose(env.INIT_XYZS, s1)
    assert 4 <= len(w1) <= 5
    box = env.WAYPOINT_BOX
    assert np.all(w1 >= box[:, 0]) and np.all(w1 <= box[:, 1])
    gaps = np.linalg.norm(np.diff(w1, axis=0), axis=1)
    assert np.all(gaps >= env.MIN_SPACING - 1e-9)
    env.close()


def test_index_advances_when_drone_is_at_waypoint():
    env = WaypointEnv(num_waypoints=3)
    env.reset(seed=0)
    assert env.wp_idx == 0
    for k in range(len(env.waypoints) - 1):
        _teleport(env, env.waypoints[k])
        for _ in range(env._dwell_steps):
            env._update_waypoint()
        assert env.wp_idx == k + 1
        np.testing.assert_allclose(env.TARGET_POS, env.waypoints[k + 1])
        assert env._computeInfo()["waypoint_idx"] == k + 1
    # Final waypoint: reached, then held -> course complete -> truncated.
    _teleport(env, env.waypoints[-1])
    for _ in range(env._hold_steps):
        env._update_waypoint()
    assert env.waypoints_reached == len(env.waypoints)
    assert env.course_complete and env._computeTerminated()
    env.close()


def test_final_waypoint_bonus_paid_once():
    env = WaypointEnv(num_waypoints=2)
    env.reset(seed=0)
    env.wp_idx = 1
    env.TARGET_POS = env.waypoints[1].copy()
    bonuses = []
    for _ in range(3):  # enter, leave, re-enter the final radius
        _teleport(env, env.waypoints[1])
        for _ in range(env._dwell_steps):
            env._update_waypoint()
            bonuses.append(env._step_bonus)
        _teleport(env, env.waypoints[1] + np.array([0.0, 0.0, 0.5]))
        env._update_waypoint()
        bonuses.append(env._step_bonus)
    assert sum(b > 0 for b in bonuses) == 1
    assert env.waypoints_reached == 1 and not env.course_complete
    env.close()


def test_away_from_waypoint_does_not_advance():
    env = WaypointEnv()
    env.reset(seed=0)
    _teleport(env, env.waypoints[0] + np.array([0.0, 0.0, 0.3]))
    for _ in range(10):
        env._update_waypoint()
    assert env.wp_idx == 0
    env.close()


def test_timed_mode_advances_with_time():
    env = WaypointEnv(mode="timed", timed_period_sec=0.5, num_waypoints=4)
    env.reset(seed=0)
    for _ in range(int(0.5 * env.CTRL_FREQ) + 1):
        env._update_waypoint()
    assert env.wp_idx == 1
    env.close()


def test_step_info_and_trajectory_extras():
    env = WaypointEnv()
    traj = run_episode(env, _Zero(), seed=3, max_steps=20)
    assert "waypoints" in traj["meta"]
    wps = traj["meta"]["waypoints"]
    assert isinstance(wps, list) and isinstance(wps[0], list) and len(wps[0]) == 3
    np.testing.assert_allclose(traj["target"][0], wps[0])
    _, r, _, _, info = env.step(np.zeros((1, 4), dtype=np.float32))
    assert np.isfinite(r) and "waypoint_idx" in info
    assert info["is_success"] is False and info["crashed"] is False
    env.close()


class _Zero:
    name = "zero"

    def reset(self):
        pass

    def act(self, obs, env):
        return np.zeros((1, 4), dtype=np.float32)
