"""HoverEnv: Gymnasium API compliance and basic dynamics."""

import numpy as np
from gymnasium.utils.env_checker import check_env

from quadrl.envs import HoverEnv


def test_env_passes_gymnasium_checks():
    env = HoverEnv()
    check_env(env, skip_render_check=True)
    env.close()


def test_reset_is_reproducible():
    env = HoverEnv()
    o1, _ = env.reset(seed=123)
    o2, _ = env.reset(seed=123)
    np.testing.assert_allclose(o1, o2)
    env.close()


def test_observation_is_target_relative():
    env = HoverEnv(target_pos=(0.0, 0.0, 1.0))
    obs, _ = env.reset(seed=0)
    pos = env._getDroneStateVector(0)[0:3]
    np.testing.assert_allclose(obs[0, 0:3], pos - env.TARGET_POS, atol=1e-5)
    env.close()


def test_random_rollout_runs():
    env = HoverEnv()
    env.reset(seed=0)
    for _ in range(50):
        _, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(r)
        assert "dist_to_target" in info
        if term or trunc:
            env.reset()
    env.close()
