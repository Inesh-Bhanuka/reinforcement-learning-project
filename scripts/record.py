"""Roll out controllers and save their trajectories for the visualisers.

    python scripts/record.py --model models/hover_ppo.zip --seeds 0 1 2
    python scripts/record.py --model models/hover_ppo.zip --pid --env hover --seeds 0-4
    python scripts/record.py --pid --env waypoint --episode-len 20

Each episode is written to ``<out>/<env>_<controller>_seed<N>.npz`` in the shared
trajectory format (see ``quadrl/rollout.py``). Feed the files to
``scripts/replay.py``, ``scripts/render_video.py`` or ``scripts/export_viewer.py``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from quadrl.rollout import PPOController, run_episode, save_trajectory, tracking_metrics


def parse_seeds(items: list[str]) -> list[int]:
    """Accept ``0 1 2``, ``0,1,2`` and ranges like ``0-4``."""
    seeds: list[int] = []
    for item in items:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part[1:]:
                lo, hi = part.split("-", 1)
                seeds.extend(range(int(lo), int(hi) + 1))
            else:
                seeds.append(int(part))
    return seeds


def make_env(kind: str, episode_len: float | None):
    kwargs = {} if episode_len is None else {"episode_len_sec": episode_len}
    if kind == "hover":
        from quadrl.envs import HoverEnv

        return HoverEnv(**kwargs)
    if kind == "waypoint":
        try:
            from quadrl.envs.waypoint_env import WaypointEnv
        except ImportError as e:
            sys.exit(f"error: --env waypoint needs quadrl/envs/waypoint_env.py (WaypointEnv), "
                     f"which isn't available in this checkout ({e}).")
        return WaypointEnv(**kwargs)
    raise ValueError(kind)


def make_pid():
    try:
        from quadrl.baselines.pid import PIDController
    except ImportError as e:
        sys.exit(f"error: --pid needs quadrl/baselines/pid.py (PIDController), "
                 f"which isn't available in this checkout ({e}).")
    return PIDController()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", default=[],
                   help="PPO .zip to roll out (repeatable). Use NAME=PATH to set the legend label.")
    p.add_argument("--pid", action="store_true", help="also roll out the PID baseline")
    p.add_argument("--env", choices=["hover", "waypoint"], default="hover")
    p.add_argument("--seeds", nargs="+", default=["0"], help="e.g. 0 1 2, 0,1,2 or 0-4")
    p.add_argument("--episode-len", type=float, default=None, help="episode length in seconds (env default if omitted)")
    p.add_argument("--max-steps", type=int, default=None, help="cap on control steps per episode")
    p.add_argument("--out", default="results/trajectories", help="output directory")
    args = p.parse_args(argv)

    controllers = []
    for spec in args.model:
        name, path = "PPO", spec
        if "=" in spec and not Path(spec).exists():
            name, path = spec.split("=", 1)
        if not Path(path).exists():
            sys.exit(f"error: model not found: {path}")
        controllers.append(PPOController(path, name=name or "PPO"))
    if args.pid:
        controllers.append(make_pid())
    if not controllers:
        p.error("nothing to record: pass --model PATH and/or --pid")

    env = make_env(args.env, args.episode_len)
    out = Path(args.out)
    try:
        for ctrl in controllers:
            for seed in parse_seeds(args.seeds):
                traj = run_episode(env, ctrl, seed=seed, max_steps=args.max_steps)
                tag = re.sub(r"[^a-z0-9]+", "_", ctrl.name.lower()).strip("_") or "ctrl"
                path = out / f"{args.env}_{tag}_seed{seed}.npz"
                save_trajectory(traj, path)
                m = tracking_metrics(traj)
                print(f"{path}  steps={len(traj['t'])}  crashed={m['crashed']}  "
                      f"mean_err={m['mean_err_m']:.3f} m  settle={m['settle_time_s']}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
