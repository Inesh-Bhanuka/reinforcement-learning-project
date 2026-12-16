"""Smoothness / precision shaping of the robust envs (quadrl.envs.robust_env.SmoothnessMixin)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from quadrl.envs import HoverEnv, RobustHoverEnv, RobustWaypointEnv
from quadrl.envs.robust_env import SMOOTH_PRESET, SmoothWeights
from quadrl.randomization import ROBUST_TRAIN_CONFIG, randomized

ROOT = Path(__file__).resolve().parents[1]
HOVER_START = dict(start_box=((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)))


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rewards(env, actions, seed=0):
    env.reset(seed=seed)
    return [env.step(np.asarray(a, dtype=np.float32).reshape(1, 4))[1] for a in actions]


def _actions(n=30, seed=1):
    return np.random.default_rng(seed).uniform(-0.3, 0.3, size=(n, 4))


def test_default_reward_is_unchanged():
    """smooth_weights=None (the default) gives exactly HoverEnv's reward, as for the Phase 3 models."""
    env = RobustHoverEnv()
    assert env.SMOOTH_WEIGHTS is None and env.smooth_terms() == {}
    env.reset(seed=0)
    for a in _actions():
        _, r, *_ = env.step(a.astype(np.float32).reshape(1, 4))
        assert r == HoverEnv._computeReward(env)
    env.close()


def test_zero_weights_match_default_and_obs_is_unchanged():
    a = _actions()
    e0, e1 = RobustHoverEnv(), RobustHoverEnv(smooth_weights=SmoothWeights())
    assert e0.observation_space == e1.observation_space and e1.observation_space.shape == (1, 111)
    np.testing.assert_array_equal(_rewards(e0, a), _rewards(e1, a))
    e0.close(), e1.close()


def test_constant_actions_have_zero_rate_and_jerk():
    env = RobustHoverEnv(smooth_weights=SMOOTH_PRESET, **HOVER_START)
    env.reset(seed=0)
    for _ in range(4):  # the buffer starts at zeros; after 3 equal commands both differences are 0
        env.step(np.full((1, 4), 0.2, dtype=np.float32))
    t = env.smooth_terms()
    assert t["rate"] == 0.0 and t["jerk"] == 0.0
    env.close()


def test_oscillating_actions_are_penalised_in_hover_rpm_units():
    w = SmoothWeights(rate=1.0, jerk=0.5)
    env = RobustHoverEnv(smooth_weights=w, **HOVER_START)
    env.reset(seed=0)
    d = 0.1
    for k in range(6):  # +d, -d, +d, ...
        env.step(np.full((1, 4), d if k % 2 == 0 else -d, dtype=np.float32))
    t = env.smooth_terms()
    du = 2 * d * env.ACTION_SCALE  # per motor, as a fraction of hover RPM
    assert t["rate"] == pytest.approx(-w.rate * du * 2)  # ||(du, du, du, du)|| = 2 du
    assert t["jerk"] == pytest.approx(-w.jerk * 2 * du * 2)  # second difference of an alternation = 2x the first
    assert t["rate"] < 0 and t["jerk"] < 0
    env.close()


def test_rate_penalty_is_independent_of_action_scale():
    """The same RPM change costs the same at +/-5% and +/-25% authority."""
    w = SmoothWeights(rate=1.0, jerk=1.0)
    out = {}
    for scale in (0.05, 0.25):
        env = RobustHoverEnv(smooth_weights=w, action_scale=scale, **HOVER_START)
        env.reset(seed=0)
        env.step(np.full((1, 4), 0.01 / scale, dtype=np.float32))  # +1% hover RPM on every motor
        out[scale] = env.smooth_terms()
        env.close()
    assert out[0.05]["rate"] == pytest.approx(out[0.25]["rate"]) == pytest.approx(-0.02)
    assert out[0.05]["jerk"] == pytest.approx(out[0.25]["jerk"])


def test_precision_bonus_and_smooth_scale():
    w = SmoothWeights(precision=0.5, precision_scale=0.03)
    env = RobustHoverEnv(smooth_weights=w, target_pos=(0.0, 0.0, 1.0), **HOVER_START)
    env.reset(seed=0)
    env.step(np.zeros((1, 4), dtype=np.float32))
    dist = np.linalg.norm(env._getDroneStateVector(0)[0:3] - env.TARGET_POS)
    assert dist < 0.01
    assert env.smooth_terms()["precision"] == pytest.approx(0.5 * np.exp(-dist / 0.03))
    env.TARGET_POS = np.array([0.3, 0.0, 1.0])  # 10 decay lengths away: bonus ~ 0
    assert env.smooth_terms()["precision"] < 0.5 * np.exp(-9)
    # smooth_scale multiplies the added terms; 0 gives back the base reward
    env.TARGET_POS = np.array([0.0, 0.0, 1.0])
    env.set_smooth_scale(0.0)
    _, r, *_ = env.step(np.zeros((1, 4), dtype=np.float32))
    assert r == pytest.approx(HoverEnv._computeReward(env))
    env.set_smooth_scale(1.0)
    _, r, *_ = env.step(np.zeros((1, 4), dtype=np.float32))
    assert r == pytest.approx(HoverEnv._computeReward(env) + sum(env.smooth_terms().values()))
    env.close()


def test_tilt_and_spin_terms_are_non_positive_and_extra_terms_change_reward():
    a = np.array([[0.3, -0.3, 0.3, -0.3]] * 20)  # a strong yaw/roll mix to make it tilt and spin
    env = RobustHoverEnv(smooth_weights=SMOOTH_PRESET, **HOVER_START)
    base = RobustHoverEnv(**HOVER_START)
    r_s, r_b = _rewards(env, a), _rewards(base, a)
    t = env.smooth_terms()
    assert t["tilt"] <= 0 and t["spin"] < 0
    assert not np.allclose(r_s, r_b)
    env.close(), base.close()


def test_smoothness_with_randomisation_and_waypoints():
    env = randomized(RobustHoverEnv)(randomization=ROBUST_TRAIN_CONFIG, smooth_weights=SMOOTH_PRESET)
    env.reset(seed=3)
    for a in _actions(10):
        _, r, *_ = env.step(a.astype(np.float32).reshape(1, 4))
        assert np.isfinite(r)
    assert env.trajectory_extras()["smooth_weights"]["rate"] == SMOOTH_PRESET.rate
    env.close()
    wp = RobustWaypointEnv(smooth_weights=SMOOTH_PRESET)
    wp.reset(seed=0)
    wp.step(np.zeros((1, 4), dtype=np.float32))
    assert set(wp.smooth_terms()) == {"rate", "jerk", "tilt", "spin", "precision"}
    wp.close()


def test_train_robust_smooth_flags():
    tr = _load_script("train_robust")
    assert tr.smooth_weights_from_args(tr.parse_args([])) is None
    assert tr.smooth_weights_from_args(tr.parse_args(["--smooth"])) == SMOOTH_PRESET
    w = tr.smooth_weights_from_args(tr.parse_args(["--smooth", "--smooth-rate", "2", "--precision-scale", "0.05"]))
    assert w.rate == 2.0 and w.precision_scale == 0.05 and w.jerk == SMOOTH_PRESET.jerk


def test_robustness_presets_keep_old_lists_and_colours_are_distinct():
    rb = _load_script("robustness")
    assert rb.PRESETS["phase1"] == ["PPO", "PID", "PID (full authority)"]
    assert rb.PRESETS["phase3"] == [
        "PPO nominal",
        "PPO robust",
        "PPO robust, no integral",
        "PID ±5%",
        "PID ±25%",
        "PID full",
    ]
    cols = [rb.COLORS[c] for c in rb.PRESETS["phase3b"]]
    assert cols == ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
