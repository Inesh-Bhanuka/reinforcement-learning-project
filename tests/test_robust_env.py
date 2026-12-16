"""Robust envs: wider authority, error integral, motor model, curriculum, training smoke test."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from quadrl.baselines import PIDController, full_authority, rpm_to_action
from quadrl.envs import HoverEnv, RobustHoverEnv, RobustWaypointEnv
from quadrl.randomization import ROBUST_TRAIN_CONFIG, RandomizationConfig, randomized, sample_params
from quadrl.rollout import run_episode

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- action scale
def test_hover_env_default_mapping_is_unchanged():
    env = HoverEnv()
    a = np.array([[-1.0, -0.3, 0.0, 1.0]])
    np.testing.assert_allclose(env._preprocessAction(a), env.HOVER_RPM * (1 + 0.05 * a))
    assert env.observation_space.shape == (1, 72)
    env.close()


def test_robust_env_action_scale_and_pid_inverse():
    env = RobustHoverEnv()
    assert env.ACTION_SCALE == 0.25 and env.CTRL_FREQ == 48
    a = np.array([[-1.0, -0.5, 0.0, 1.0]])
    rpm = env._preprocessAction(a)
    np.testing.assert_allclose(rpm, env.HOVER_RPM * (1 + 0.25 * a))
    assert rpm.max() <= env.MAX_RPM
    np.testing.assert_allclose(rpm_to_action(rpm, env.HOVER_RPM, env.ACTION_SCALE), a, atol=1e-9)
    env.close()


def test_action_scale_clips_at_max_rpm():
    env = HoverEnv(action_scale=1.0)
    rpm = env._preprocessAction(np.array([[1.0, 1.0, -2.0, 0.0]]))
    assert rpm[0, 0] == pytest.approx(env.MAX_RPM) and rpm[0, 2] == 0.0
    env.close()


def test_full_authority_uses_env_action_scale():
    env = full_authority(RobustHoverEnv)()
    assert env.action_space.low[0, 0] == pytest.approx(-4.0)  # -1 / 0.25
    assert env.action_space.high[0, 0] == pytest.approx((env.MAX_RPM / env.HOVER_RPM - 1) / 0.25)
    env.close()


def test_pid_same_authority_hovers_in_robust_env():
    env = RobustHoverEnv(episode_len_sec=8)
    traj = run_episode(env, PIDController(clip=True), seed=0)
    env.close()
    assert not traj["meta"]["crashed"]
    assert np.abs(traj["action"]).max() <= 1.0
    assert np.linalg.norm(traj["pos"][-1] - traj["target"][-1]) < 0.05


# --------------------------------------------------------------------------- integral observation
@pytest.mark.parametrize("kwargs,shape", [({}, 111), ({"integral_obs": False}, 108), ({"error_history": 2}, 117)])
def test_robust_obs_shape(kwargs, shape):
    env = RobustHoverEnv(**kwargs)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (1, shape)
    obs, *_ = env.step(np.zeros((1, 4), dtype=np.float32))
    assert obs.shape == (1, shape)
    env.close()


def test_integral_accumulates_under_constant_offset_and_resets():
    env = RobustHoverEnv(start_box=((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)))
    env.reset(seed=0)
    # Hover RPM holds the drone (nearly) still at (0, 0, 1); put the target 0.1 m away in x.
    env.TARGET_POS = np.array([0.1, 0.0, 1.0])
    expected = np.zeros(3)
    a = np.exp(-env.CTRL_TIMESTEP / env.INTEGRAL_TAU)
    for _ in range(24):
        obs, *_ = env.step(np.zeros((1, 4), dtype=np.float32))
        err = obs[0, 0:3].astype(float)
        expected = a * expected + env.CTRL_TIMESTEP * np.clip(err, -0.2, 0.2)
    assert env.err_integral[0] < -0.04  # ~0.5 s x -0.1 m
    np.testing.assert_allclose(env.err_integral, expected, atol=1e-6)
    np.testing.assert_allclose(obs[0, -3:], expected / (0.2 * 4.0), atol=1e-6)
    obs, _ = env.reset(seed=1)
    np.testing.assert_array_equal(env.err_integral, 0.0)
    np.testing.assert_array_equal(obs[0, -3:], 0.0)
    env.close()


def test_integral_is_clipped_and_bounded():
    env = RobustHoverEnv(start_box=((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)))
    env.reset(seed=0)
    env.TARGET_POS = np.array([1.5, 0.0, 1.0])  # far: error clipped to 0.2 m
    for _ in range(10):
        obs, *_ = env.step(np.zeros((1, 4), dtype=np.float32))
    assert env.err_integral[0] == pytest.approx(
        -0.2 * env.CTRL_TIMESTEP * sum(np.exp(-env.CTRL_TIMESTEP / 4.0) ** k for k in range(10)), rel=1e-6
    )
    assert np.all(np.abs(obs[0, -3:]) <= 1.0)
    env.close()


@pytest.mark.parametrize("keep", [0.0, 1.0])
def test_integral_on_target_change(keep):
    env = RobustHoverEnv(start_box=((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)), integral_keep_on_target_change=keep)
    env.reset(seed=0)
    env.TARGET_POS = np.array([0.1, 0.0, 1.0])
    for _ in range(5):
        env.step(np.zeros((1, 4), dtype=np.float32))
    before = env.err_integral.copy()
    env.TARGET_POS = np.array([-0.1, 0.0, 1.0])
    env.step(np.zeros((1, 4), dtype=np.float32))
    if keep == 0.0:
        assert abs(env.err_integral[0]) < abs(before[0]) / 3  # reset, then one step of the new error
        assert env.err_integral[0] > 0
    else:
        assert env.err_integral[0] < 0  # kept, still dominated by the old error
    env.close()


def test_robust_waypoint_env_runs():
    env = RobustWaypointEnv(episode_len_sec=2)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (1, 111)
    traj = run_episode(env, PIDController(), seed=0)
    assert len(traj["t"]) > 0
    env.close()


# --------------------------------------------------------------------------- motor model
def test_first_order_motor_lag_step_response():
    tau = 0.02
    env = randomized(HoverEnv)(randomization=RandomizationConfig(motor_tau=(tau, tau)))
    env.reset(seed=0)
    cmd = np.full(4, 1.2 * env.HOVER_RPM)
    n = 12
    for _ in range(n):
        out = env.motor_rpm(cmd)
    expected = cmd + (env.HOVER_RPM - cmd) * np.exp(-n * env.PYB_TIMESTEP / tau)
    np.testing.assert_allclose(out, expected, rtol=1e-9)
    # After 5 tau the motors are within 1% of the command.
    for _ in range(int(5 * tau / env.PYB_TIMESTEP)):
        out = env.motor_rpm(cmd)
    assert np.all(np.abs(out - cmd) < 0.01 * (cmd - env.HOVER_RPM))
    env.close()


def test_physics_step_motor_delay():
    env = randomized(HoverEnv)(randomization=RandomizationConfig(motor_delay_phys=(3, 3)))
    env.reset(seed=0)
    cmds = [np.full(4, env.HOVER_RPM * (1 + 0.01 * k)) for k in range(1, 7)]
    outs = [env.motor_rpm(c) for c in cmds]
    for k in range(3):
        np.testing.assert_allclose(outs[k], env.HOVER_RPM)
    for k in range(3, 6):
        np.testing.assert_allclose(outs[k], cmds[k - 3])
    env.close()


def test_nominal_motor_model_is_transparent():
    env = randomized(HoverEnv)(randomization=RandomizationConfig())
    env.reset(seed=0)
    c = np.array([1.0, 2.0, 3.0, 4.0]) * 1000
    np.testing.assert_array_equal(env.motor_rpm(c), c)
    env.close()


# --------------------------------------------------------------------------- randomisation
def test_randomisation_is_deterministic_per_seed():
    E = randomized(RobustHoverEnv)
    trajs, params = [], []
    for _ in range(2):
        env = E(randomization=ROBUST_TRAIN_CONFIG, episode_len_sec=1.0)
        trajs.append(run_episode(env, PIDController(), seed=7))
        params.append(env.dr_params.as_dict())
        env.close()
    assert json.dumps(params[0]) == json.dumps(params[1])
    np.testing.assert_array_equal(trajs[0]["pos"], trajs[1]["pos"])
    env = E(randomization=ROBUST_TRAIN_CONFIG)
    env.reset(seed=8)
    assert env.dr_params.as_dict() != params[0]
    p = env.dr_params
    assert 0.8 <= p.mass_scale <= 1.2 and 0 <= p.motor_tau <= 0.05 and 0 <= p.motor_delay_phys <= 4
    assert np.all((p.motor_efficiency >= 0.95) & (p.motor_efficiency <= 1.05))
    assert (
        "randomization" in trajs[0]["meta"]
        and trajs[0]["meta"]["randomization"]["mass_scale"] == params[0]["mass_scale"]
    )
    env.close()


def test_phase1_configs_sample_the_same_values():
    """The Phase 3 fields are drawn after the Phase 1 ones, so old sweeps reproduce."""
    cfg = RandomizationConfig(mass_scale=(0.8, 1.2), wind_accel=(0.0, 1.5), motor_delay_steps=(0, 2))
    rng = np.random.default_rng(3)
    p = sample_params(cfg, np.random.default_rng(3), 0.027)
    mass = rng.uniform(0.8, 1.2)
    wind = rng.uniform(0.0, 1.5) * 0.027
    heading = rng.uniform(0, 2 * np.pi)
    delay = rng.integers(0, 3)
    assert p.mass_scale == mass and p.motor_delay_steps == delay
    np.testing.assert_allclose(p.wind_force, [np.cos(heading) * wind, np.sin(heading) * wind, 0.0])


def test_observation_noise_only_touches_kinematics():
    cfg = RandomizationConfig(obs_noise=1.0)
    env = randomized(RobustHoverEnv)(randomization=cfg)
    clean = RobustHoverEnv()
    o1, _ = env.reset(seed=0)
    o2, _ = clean.reset(seed=0)
    assert not np.allclose(o1[0, :12], o2[0, :12])
    np.testing.assert_allclose(o1[0, :3], o2[0, :3], atol=0.03)
    np.testing.assert_array_equal(o1[0, 12:], o2[0, 12:])
    env.close()
    clean.close()


def test_curriculum_scaling():
    assert ROBUST_TRAIN_CONFIG.scaled(1.0) == ROBUST_TRAIN_CONFIG
    nominal = ROBUST_TRAIN_CONFIG.scaled(0.0)
    assert nominal.mass_scale == (1.0, 1.0) and nominal.wind_accel == (0.0, 0.0)
    assert nominal.motor_tau == (0.0, 0.0) and nominal.motor_delay_phys == (0, 0) and nominal.obs_noise == 0.0
    half = ROBUST_TRAIN_CONFIG.scaled(0.5)
    assert half.mass_scale == pytest.approx((0.9, 1.1))


# --------------------------------------------------------------------------- training script
def test_train_robust_smoke(tmp_path):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_robust.py"),
        "--timesteps",
        "64",
        "--n-envs",
        "2",
        "--rollout-size",
        "32",
        "--batch-size",
        "16",
        "--eval-freq",
        "32",
        "--out",
        str(tmp_path),
    ]
    subprocess.run(
        cmd,
        check=True,
        cwd=ROOT,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        timeout=300,
    )
    runs = [d for d in tmp_path.iterdir() if (d / "final_model.zip").exists()]
    assert runs and (runs[0] / "best_model.zip").exists()
    from stable_baselines3 import PPO

    model = PPO.load(runs[0] / "final_model.zip", device="cpu")
    assert model.observation_space.shape == (1, 111)


# --------------------------------------------------------------------------- recording + viewer metadata
def test_record_with_perturbation_flags_stores_it_for_the_viewer(tmp_path):
    import importlib.util

    from quadrl.rollout import load_trajectory

    def load(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    load("record").main(
        [
            "--pid-robust",
            "--pid",
            "--mass",
            "1.1",
            "--wind",
            "1.0",
            "--wind-heading",
            "90",
            "--max-steps",
            "20",
            "--prefix",
            "windy",
            "--out",
            str(tmp_path),
        ]
    )
    files = sorted(tmp_path.glob("windy_*.npz"))
    assert len(files) == 2
    traj = load_trajectory(tmp_path / "windy_pid_25_seed0.npz")
    rnd = traj["meta"]["randomization"]
    assert rnd["mass_scale"] == pytest.approx(1.1) and rnd["wind_accel"] == pytest.approx(1.0)
    np.testing.assert_allclose(rnd["wind_force"], [0.0, 0.027, 0.0], atol=1e-9)
    assert traj["meta"]["env"] == "RandomizedRobustHoverEnv" and traj["meta"]["ctrl_freq"] == 48
    item = load("export_viewer").trajectory_to_json(traj, 3000)
    assert item["perturbation"]["mass_scale"] == pytest.approx(1.1)
    assert "addWindArrow" in (ROOT / "viewer" / "app.js").read_text(encoding="utf-8")
