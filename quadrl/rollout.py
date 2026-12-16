"""Shared rollout + trajectory format used by evaluation, baselines and the visualizer.

A *controller* is anything with ``reset()`` and ``act(obs, env) -> action``, where
``action`` has the env's action shape (1, 4) in [-1, 1].

A *trajectory* is a dict of NumPy arrays (one row per control step), saved as
``.npz`` with a JSON ``meta`` string:

    t        (T,)    time in seconds
    pos      (T, 3)  world position [m]
    quat     (T, 4)  orientation quaternion (x, y, z, w)
    rpy      (T, 3)  roll, pitch, yaw [rad]
    vel      (T, 3)  world velocity [m/s]
    target   (T, 3)  active target / waypoint position [m]
    action   (T, 4)  normalised action sent to the env
    reward   (T,)
    meta     dict    controller, seed, env class, ctrl_freq, crashed, any env extras
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Controller(Protocol):
    """Anything that can fly an env: ``reset()`` per episode, ``act(obs, env)`` per control step."""

    name: str

    def reset(self) -> None: ...

    def act(self, obs: np.ndarray, env: Any) -> np.ndarray: ...


class PPOController:
    """Wraps a saved Stable-Baselines3 PPO policy."""

    def __init__(self, model_path: str | Path, name: str = "PPO"):
        from stable_baselines3 import PPO

        self.model = PPO.load(str(model_path), device="cpu")
        self.name = name

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, env: Any) -> np.ndarray:
        action, _ = self.model.predict(obs, deterministic=True)
        return action


def run_episode(
    env: Any, controller: Controller, seed: int | None = None, max_steps: int | None = None
) -> dict[str, Any]:
    """Roll out one episode and return a trajectory dict (see module docstring)."""
    obs, info = env.reset(seed=seed)
    controller.reset()
    rows: dict[str, list] = {k: [] for k in ("t", "pos", "quat", "rpy", "vel", "target", "action", "reward")}
    crashed, steps = False, 0
    while True:
        action = np.asarray(controller.act(obs, env), dtype=np.float32).reshape(env.action_space.shape)
        obs, reward, terminated, truncated, info = env.step(action)
        s = env._getDroneStateVector(0)
        rows["t"].append(env.step_counter / env.PYB_FREQ)
        rows["pos"].append(s[0:3])
        rows["quat"].append(s[3:7])
        rows["rpy"].append(s[7:10])
        rows["vel"].append(s[10:13])
        rows["target"].append(np.array(env.TARGET_POS, dtype=float))
        rows["action"].append(action.reshape(-1))
        rows["reward"].append(float(reward))
        steps += 1
        if terminated or truncated or (max_steps is not None and steps >= max_steps):
            # Envs that can also terminate on success say which it was.
            crashed = bool(info.get("crashed", terminated))
            break
    traj: dict[str, Any] = {k: np.asarray(v) for k, v in rows.items()}
    traj["meta"] = {
        "controller": getattr(controller, "name", type(controller).__name__),
        "seed": seed,
        "env": type(env).__name__,
        "ctrl_freq": int(env.CTRL_FREQ),
        "crashed": crashed,
        **getattr(env, "trajectory_extras", dict)(),
    }
    return traj


def save_trajectory(traj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in traj.items() if k != "meta"}
    np.savez_compressed(path, meta=json.dumps(traj["meta"]), **arrays)


def load_trajectory(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        traj = {k: d[k] for k in d.files if k != "meta"}
        traj["meta"] = json.loads(str(d["meta"]))
    return traj


def tracking_metrics(traj: dict, settle_tol: float = 0.1, skip_sec: float = 3.0) -> dict:
    """Standard hover/waypoint metrics used across the project."""
    err = traj["pos"] - traj["target"]
    dist = np.linalg.norm(err, axis=1)
    f = traj["meta"]["ctrl_freq"]
    settle = None
    for i in range(len(dist)):
        if (dist[i:] < settle_tol).all():
            settle = i / f
            break
    k = int(skip_sec * f)
    tail = dist[k:] if len(dist) > k else dist[-1:]
    return {
        "crashed": traj["meta"]["crashed"],
        "duration_s": len(dist) / f,
        "settle_time_s": settle,
        "mean_err_m": float(tail.mean()),
        "rms_err_m": float(np.sqrt((tail**2).mean())),
        "max_tilt_deg": float(np.degrees(np.abs(traj["rpy"][:, :2]).max())),
        "action_smoothness": float(np.abs(np.diff(traj["action"], axis=0)).mean()) if len(dist) > 1 else 0.0,
    }
