"""Quick throughput benchmark: environment control steps per second (single process).

    python scripts/dev/benchmark.py            # ~20 s
    python scripts/dev/benchmark.py --steps 5000 --repeat 5

Every env is stepped with a constant hover action (``a = 0``), resetting on episode
end (only the ``step`` calls are timed); ``rollout`` adds :func:`quadrl.rollout.run_episode` with a PPO policy on top.
The best of ``--repeat`` runs is reported, to damp scheduler noise.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _envs() -> dict:
    from quadrl.envs import GateRaceEnv, HoverEnv, RobustHoverEnv, WaypointEnv
    from quadrl.envs.robust_env import SMOOTH_PRESET
    from quadrl.randomization import ROBUST_TRAIN_CONFIG, randomized

    return {
        "HoverEnv": HoverEnv,
        "WaypointEnv": WaypointEnv,
        "RobustHoverEnv + DR + smooth": lambda: randomized(RobustHoverEnv)(
            randomization=ROBUST_TRAIN_CONFIG, smooth_weights=SMOOTH_PRESET
        ),
        "GateRaceEnv": GateRaceEnv,
    }


def bench_env(make, steps: int) -> float:
    env = make()
    env.reset(seed=0)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    dt = 0.0  # step time only: resets (URDF reloads) are library cost and would dominate
    for _ in range(steps):
        t0 = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(action)
        dt += time.perf_counter() - t0
        if terminated or truncated:
            env.reset()
    env.close()
    return steps / dt


def bench_rollout(episodes: int) -> float:
    from quadrl.envs import RobustHoverEnv
    from quadrl.rollout import PPOController, run_episode

    env = RobustHoverEnv()
    ctrl = PPOController(ROOT / "models" / "hover_smooth_ppo.zip")
    n, t0 = 0, time.perf_counter()
    for seed in range(episodes):
        n += len(run_episode(env, ctrl, seed=seed)["t"])
    dt = time.perf_counter() - t0
    env.close()
    return n / dt


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3000, help="control steps per env and run")
    ap.add_argument("--repeat", type=int, default=3, help="runs per env; the best is reported")
    ap.add_argument("--episodes", type=int, default=3, help="PPO rollout episodes per run")
    args = ap.parse_args(argv)

    for name, make in _envs().items():
        best = max(bench_env(make, args.steps) for _ in range(args.repeat))
        print(f"{name:32s} {best:8.0f} steps/s")
    best = max(bench_rollout(args.episodes) for _ in range(args.repeat))
    print(f"{'run_episode + PPO (robust hover)':32s} {best:8.0f} steps/s")


if __name__ == "__main__":
    main()
