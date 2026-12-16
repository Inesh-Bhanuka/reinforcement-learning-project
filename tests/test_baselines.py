"""PID baselines, full-authority envs and domain randomisation."""

import numpy as np
import pybullet as p
import pytest

from quadrl.baselines import FullAuthorityHoverEnv, PIDController, full_authority, rpm_to_action
from quadrl.envs import HoverEnv
from quadrl.randomization import RandomizationConfig, RandomizedHoverEnv, randomized
from quadrl.rollout import run_episode, tracking_metrics


def body_mass(env) -> float:
    return p.getDynamicsInfo(env.DRONE_IDS[0], -1, physicsClientId=env.CLIENT)[0]


# --------------------------------------------------------------------------- PID
def test_rpm_to_action_inverts_env_mapping():
    env = HoverEnv()
    a = np.array([[-1.0, -0.3, 0.0, 0.7]])
    rpm = env._preprocessAction(a)
    np.testing.assert_allclose(rpm_to_action(rpm, env.HOVER_RPM), a, atol=1e-9)
    env.close()


@pytest.mark.parametrize("clip", [True, False])
def test_pid_hovers_in_nominal_env(clip):
    env = (HoverEnv if clip else FullAuthorityHoverEnv)(episode_len_sec=8)
    traj = run_episode(env, PIDController(clip=clip), seed=0)
    env.close()
    assert not traj["meta"]["crashed"]
    final_err = np.linalg.norm(traj["pos"][-1] - traj["target"][-1])
    assert final_err < 0.05
    if clip:
        assert np.abs(traj["action"]).max() <= 1.0


def test_pid_follows_a_moved_target():
    env = HoverEnv(episode_len_sec=8)
    env.TARGET_POS = np.array([0.3, -0.2, 0.8])
    traj = run_episode(env, PIDController(), seed=1)
    env.close()
    assert not traj["meta"]["crashed"]
    assert np.linalg.norm(traj["pos"][-1] - env.TARGET_POS) < 0.05


def test_unclipped_pid_requires_full_authority_env():
    env = HoverEnv()
    obs, _ = env.reset(seed=0)
    with pytest.raises(ValueError):
        PIDController(clip=False).act(obs, env)
    env.close()


def test_full_authority_env_widens_action_space_and_clips_rpm():
    env = FullAuthorityHoverEnv()
    assert env.action_space.low.min() == pytest.approx(-20.0)
    assert env.action_space.high.max() > 1.0
    rpm = env._preprocessAction(np.array([[-50.0, 0.0, 5.0, 50.0]]))
    np.testing.assert_allclose(rpm[0], [0.0, env.HOVER_RPM, 1.25 * env.HOVER_RPM, env.MAX_RPM])
    assert full_authority(FullAuthorityHoverEnv) is FullAuthorityHoverEnv
    env.close()


# ----------------------------------------------------------------- randomisation
CFG = RandomizationConfig(mass_scale=(0.8, 1.2), wind_accel=(0.5, 1.5), gust_std_accel=0.3, motor_delay_steps=(0, 2))


def test_nominal_config_does_not_change_the_env():
    env, ref = RandomizedHoverEnv(), HoverEnv()
    env.reset(seed=4), ref.reset(seed=4)
    a = np.full((1, 4), 0.3, dtype=np.float32)
    for _ in range(30):
        o1, *_ = env.step(a)
        o2, *_ = ref.step(a)
    np.testing.assert_allclose(o1, o2, atol=1e-6)
    env.close(), ref.close()


def test_mass_is_randomised_and_reproducible():
    env = RandomizedHoverEnv(randomization=CFG)
    env.reset(seed=7)
    m1, params1 = body_mass(env), env.dr_params
    assert m1 == pytest.approx(env.M * params1.mass_scale)
    assert 0.8 * env.M <= m1 <= 1.2 * env.M
    env.reset(seed=8)
    assert body_mass(env) != pytest.approx(m1)
    env.reset(seed=7)
    assert body_mass(env) == pytest.approx(m1)
    np.testing.assert_allclose(env.dr_params.wind_force, params1.wind_force)
    env.close()


def test_controller_is_not_told_the_true_mass():
    env = RandomizedHoverEnv(randomization=RandomizationConfig(mass_scale=(1.2, 1.2)))
    nominal = HoverEnv()
    env.reset(seed=0)
    assert pytest.approx(nominal.HOVER_RPM) == env.HOVER_RPM
    assert body_mass(env) == pytest.approx(1.2 * env.M)
    env.close(), nominal.close()


def test_wind_pushes_the_drone_downwind_deterministically():
    cfg = RandomizationConfig(wind_accel=(1.0, 1.0), wind_heading=(0.0, 0.0), gust_std_accel=0.2)

    def drift(seed):
        env = RandomizedHoverEnv(randomization=cfg, start_box=((0, 0), (0, 0), (1, 1)))
        env.reset(seed=seed)
        start = env._getDroneStateVector(0)[0:3]
        for _ in range(15):  # 0.5 s at hover RPM: wind is the only horizontal force
            env.step(np.zeros((1, 4), dtype=np.float32))
        d = env._getDroneStateVector(0)[0:3] - start
        env.close()
        return d

    d1, d2, d3 = drift(0), drift(0), drift(1)
    np.testing.assert_allclose(d1, d2)  # same seed -> identical gusts
    assert not np.allclose(d1, d3)  # different seed -> different gusts
    # 1 m/s^2 along +x for 0.5 s moves ~0.5*a*t^2 = 0.125 m; it must act every physics step.
    assert 0.09 < d1[0] < 0.16
    assert abs(d1[1]) < 0.05


def test_motor_delay_postpones_commands():
    env = RandomizedHoverEnv(randomization=RandomizationConfig(motor_delay_steps=(2, 2)))
    env.reset(seed=0)
    outs = [env._preprocessAction(np.full((1, 4), v)) for v in (0.2, 0.4, 0.6)]
    np.testing.assert_allclose(outs[0], env.HOVER_RPM)
    np.testing.assert_allclose(outs[1], env.HOVER_RPM)
    np.testing.assert_allclose(outs[2], env.HOVER_RPM * 1.01)
    env.close()


def test_wrapper_works_on_subclasses_and_records_params():
    class TallTargetEnv(HoverEnv):
        pass

    Env = randomized(full_authority(TallTargetEnv))
    assert issubclass(Env, TallTargetEnv) and Env.FULL_AUTHORITY
    env = Env(randomization=CFG, episode_len_sec=2)
    traj = run_episode(env, PIDController(clip=False), seed=3)
    env.close()
    assert traj["meta"]["randomization"]["mass_scale"] == pytest.approx(env.dr_params.mass_scale)
    assert np.isfinite(tracking_metrics(traj)["mean_err_m"])
    with pytest.raises(TypeError):
        randomized(dict)
