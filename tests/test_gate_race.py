"""Gate racing: track geometry, gate crossing, race env, warm start and the PID racer."""

import numpy as np
import pybullet as p
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from quadrl.envs import TRACKS, GateRaceEnv
from quadrl.envs.gate_race_env import gate_crossing, gate_normal
from quadrl.warmstart import expand_state_dict

GATE = {"pos": [1.0, 0.0, 1.0], "yaw": 0.0, "size": 0.6}  # normal +x, opening in the y-z plane


def _teleport(env, pos):
    p.resetBasePositionAndOrientation(env.DRONE_IDS[0], list(pos), [0, 0, 0, 1], physicsClientId=env.CLIENT)
    p.resetBaseVelocity(env.DRONE_IDS[0], [0, 0, 0], [0, 0, 0], physicsClientId=env.CLIENT)
    env._updateAndStoreKinematicInformation()


def _move(env, p0, p1):
    """Pretend the drone moved from p0 to p1 during the last control step; return the step reward."""
    env._prev_pos = np.asarray(p0, float)
    env._prev_dist = float(np.linalg.norm(env.TARGET_POS - env._prev_pos))
    _teleport(env, p1)
    env._update_race()
    return env._computeReward()


def _through(g, before=0.2, after=0.2, offset=(0.0, 0.0)):
    c, n = np.asarray(g["pos"], float), gate_normal(g["yaw"])
    t = np.array([-np.sin(g["yaw"]), np.cos(g["yaw"]), 0.0])
    side = c + offset[0] * t + np.array([0, 0, offset[1]])
    return side - before * n, side + after * n


# ----------------------------------------------------------------------------- geometry
def test_crossing_through_opening_passes():
    assert gate_crossing([0.8, 0.1, 1.1], [1.2, 0.1, 1.1], GATE, drone_radius=0.06) == ("pass", 1)
    # yawed gate: normal along +y
    g = {"pos": [0.0, 1.0, 1.0], "yaw": np.pi / 2, "size": 0.6}
    assert gate_crossing([0.1, 0.9, 1.0], [0.1, 1.1, 1.0], g) == ("pass", 1)
    assert gate_crossing([0.0, 1.1, 1.0], [0.0, 0.9, 1.0], g) == ("pass", -1)


def test_crossing_outside_opening_does_not_pass():
    # through the frame (within 0.3 + 0.04 of the centre, outside the shrunken opening) -> hit
    assert gate_crossing([0.8, 0.28, 1.0], [1.2, 0.28, 1.0], GATE, drone_radius=0.06)[0] == "hit"
    assert gate_crossing([0.8, 0.0, 1.31], [1.2, 0.0, 1.31], GATE, drone_radius=0.0)[0] == "hit"
    # well outside the frame -> nothing
    assert gate_crossing([0.8, 0.8, 1.0], [1.2, 0.8, 1.0], GATE, drone_radius=0.06) == (None, 1)
    # not crossing the plane at all, even right next to the centre
    assert gate_crossing([0.8, 0.0, 1.0], [0.99, 0.0, 1.0], GATE) == (None, 0)


def test_backward_crossing_does_not_count():
    env = GateRaceEnv(track="circle", laps=1)
    env.reset(seed=0)
    g0 = env.gates[0]
    a, b = _through(g0)
    _move(env, b, a)  # backwards through gate 0
    assert env.gates_passed == 0 and env.gate_idx == 0 and not env.frame_hit
    _move(env, a, b)  # forwards
    assert env.gates_passed == 1 and env.gate_idx == 1
    env.close()


def test_frame_hit_is_a_crash():
    env = GateRaceEnv(track="circle")
    env.reset(seed=0)
    a, b = _through(env.gates[0], offset=(0.29, 0.0))
    r = _move(env, a, b)
    assert env.frame_hit and env._computeTerminated() and env.gates_passed == 0
    assert r < -env.CRASH_PENALTY
    env.close()


# ----------------------------------------------------------------------------- laps and reward
def test_lap_counting_and_finish():
    env = GateRaceEnv(track="circle", laps=2)
    env.reset(seed=0)
    n = len(env.gates)
    assert env.gates_total == 2 * n
    for k in range(2 * n):
        a, b = _through(env.gate(k))
        _move(env, a, b)
        env._ctrl_steps += 10  # pretend time passes between gates
        assert env.gates_passed == k + 1
        assert len(env.lap_times) == (k + 1) // n
    assert env.finished and env._computeTerminated()
    info = env._computeInfo()
    assert info["finished"] and info["laps_done"] == 2 and len(info["lap_times"]) == 2
    assert all(t > 0 for t in info["lap_times"])
    extras = env.trajectory_extras()
    assert extras["track"] == "circle" and extras["laps"] == 2 and len(extras["gates"]) == n
    assert set(extras["gates"][0]) == {"pos", "yaw", "size"}
    env.close()


def test_gate_bonus_not_farmable():
    env = GateRaceEnv(track="circle", laps=2)
    env.reset(seed=0)
    a, b = _through(env.gates[0])
    r_first = _move(env, a, b)
    assert env.gates_passed == 1
    assert env._step_bonus == env.GATE_BONUS and r_first > env.GATE_BONUS - 1
    rewards, bonuses = [], []
    for _ in range(5):  # back and forth through gate 0
        for p0, p1 in ((b, a), (a, b)):
            rewards.append(_move(env, p0, p1))
            bonuses.append(env._step_bonus)
    assert env.gates_passed == 1
    assert max(bonuses) == 0.0
    # Progress telescopes: a round trip earns nothing net (only time cost and shaping)
    assert sum(rewards) < 0
    env.close()


def test_crash_costs_remaining_time():
    """Crashing early must never beat flying on: the crash pays the time cost of the steps left."""
    env = GateRaceEnv(track="circle")
    env.reset(seed=0)
    a, b = _through(env.gates[0], offset=(0.29, 0.0))
    r = _move(env, a, b)
    assert r <= -(env.CRASH_PENALTY + env.TIME_COST * (env.MAX_STEPS - env._ctrl_steps)) + 5.0
    env.close()


# ----------------------------------------------------------------------------- obs, tracks, seeds
def test_obs_shape_and_layout():
    env = GateRaceEnv(track="figure8")
    assert env.observation_space.shape == (1, 116)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (1, 116)
    pos = env._getDroneStateVector(0)[0:3]
    np.testing.assert_allclose(obs[0, 0:3], pos - np.asarray(env.gates[0]["pos"]), atol=1e-5)
    yaw = env.gates[0]["yaw"]
    np.testing.assert_allclose(obs[0, 111:113], [np.cos(yaw), np.sin(yaw)], atol=1e-6)
    np.testing.assert_allclose(obs[0, 113:116], np.asarray(env.gates[1]["pos"]) - pos, atol=1e-5)
    env.close()
    assert GateRaceEnv(race_obs=False).observation_space.shape == (1, 111)


def test_env_passes_gymnasium_checks():
    env = GateRaceEnv()
    check_env(env, skip_render_check=True)
    env.close()


def test_tracks_fit_the_arena():
    for name, gates in TRACKS.items():
        pos = np.array([g["pos"] for g in gates])
        assert np.all(np.abs(pos[:, :2]) <= 1.7), name
        assert np.all((pos[:, 2] >= 0.5) & (pos[:, 2] <= 1.5)), name
        gaps = np.linalg.norm(np.diff(np.vstack([pos, pos[:1]]), axis=0), axis=1)
        assert gaps.min() > 0.8, name


def test_determinism_with_seed():
    env = GateRaceEnv(track=["circle", "figure8"], gate_jitter_pos=0.15, gate_jitter_yaw=0.2)
    rng = np.random.default_rng(0)
    actions = rng.uniform(-0.3, 0.3, size=(40, 1, 4)).astype(np.float32)

    def roll(seed):
        obs, _ = env.reset(seed=seed)
        out = [obs]
        for a in actions:
            out.append(env.step(a)[0])
        return env.track_name, [dict(g) for g in env.gates], np.concatenate(out)

    t1, g1, o1 = roll(5)
    t2, g2, o2 = roll(5)
    assert t1 == t2 and g1 == g2
    np.testing.assert_array_equal(o1, o2)
    _, g3, _ = roll(6)
    assert g3 != g1  # jitter differs between seeds
    env.close()


def test_registered():
    import gymnasium as gym

    env = gym.make("quadrl/GateRace-v0")
    assert env.observation_space.shape == (1, 116)
    env.close()


# ----------------------------------------------------------------------------- warm start
def test_warm_start_preserves_original_columns():
    torch.manual_seed(0)
    old = {
        "mlp_extractor.policy_net.0.weight": torch.randn(8, 5),
        "mlp_extractor.policy_net.0.bias": torch.randn(8),
        "action_net.weight": torch.randn(2, 8),
        "log_std": torch.randn(2),
    }
    new = {
        "mlp_extractor.policy_net.0.weight": torch.randn(8, 7),
        "mlp_extractor.policy_net.0.bias": torch.randn(8),
        "action_net.weight": torch.randn(2, 8),
        "log_std": torch.randn(2),
    }
    out = expand_state_dict(old, new)
    w = out["mlp_extractor.policy_net.0.weight"]
    assert torch.equal(w[:, :5], old["mlp_extractor.policy_net.0.weight"])
    assert torch.count_nonzero(w[:, 5:]) == 0
    assert torch.equal(out["action_net.weight"], old["action_net.weight"])
    with pytest.raises(ValueError):
        expand_state_dict({"a": torch.zeros(3, 3)}, {"a": torch.zeros(4, 3)})


def test_warm_start_policy_acts_like_hover_policy():
    from stable_baselines3 import PPO

    from quadrl.envs import RobustHoverEnv
    from quadrl.warmstart import warm_start_ppo

    hover = PPO("MlpPolicy", RobustHoverEnv(), policy_kwargs=dict(net_arch=dict(pi=[16], vf=[16])), device="cpu")
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "h.zip")
        hover.save(path)
        env = GateRaceEnv()
        race = warm_start_ppo(path, env, device="cpu")
    obs, _ = env.reset(seed=0)
    a_race, _ = race.predict(obs, deterministic=True)
    a_hover, _ = hover.predict(obs[:, :111], deterministic=True)
    np.testing.assert_allclose(a_race, a_hover, atol=1e-6)
    with torch.no_grad():
        v_race = race.policy.predict_values(torch.as_tensor(obs))
        v_hover = hover.policy.predict_values(torch.as_tensor(obs[:, :111]))
    np.testing.assert_allclose(v_race.numpy(), v_hover.numpy(), atol=1e-6)
    env.close()


def test_pid_racer_completes_circle():
    from quadrl.baselines.race_pid import RacePIDController
    from quadrl.rollout import run_episode

    env = GateRaceEnv(track="circle", laps=1)
    tr = run_episode(env, RacePIDController(lead=0.15, speed=1.0, a_lat=2.0, a_brake=2.0), seed=0)
    assert tr["meta"]["finished"] and tr["meta"]["gates_passed"] == 6 and len(tr["meta"]["lap_times"]) == 1
    env.close()
