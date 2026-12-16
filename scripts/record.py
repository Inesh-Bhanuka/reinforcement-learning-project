"""Roll out controllers and save their trajectories for the visualisers.

    python scripts/record.py --model models/hover_ppo.zip --seeds 0 1 2
    python scripts/record.py --model models/hover_ppo.zip --pid --env hover --seeds 0-4
    python scripts/record.py --pid --env waypoint --episode-len 20

    # Phase 3: a hard case, 1.1x mass + 1.0 m/s^2 wind, nominal vs robust PPO vs PID (+/-25%)
    python scripts/record.py --model "PPO nominal=models/hover_ppo.zip" \
        --robust-model "PPO robust=models/hover_robust_ppo.zip" --pid-robust \
        --mass 1.1 --wind 1.0 --seeds 0 --episode-len 15 --prefix windy

    # Phase 2: gate racing (GateRaceEnv); PPO racer vs the tuned PID racer
    python scripts/record.py --env race --track figure8 --model "PPO racer=models/race_ppo.zip" --pid --seeds 0

``--env race`` flies every controller in GateRaceEnv (``--track``, ``--laps``); ``--pid``
there means the PID racer (``quadrl.baselines.race_pid``, tuned ``PID_BEST`` settings).
``--robust-model`` policies (and ``--pid-robust``) fly RobustHoverEnv /
RobustWaypointEnv (+/-25% RPM, 48 Hz, error-integral observation). Any of
``--mass``, ``--wind``, ``--motor-tau-ms``, ``--motor-delay-ms`` wraps every env
in domain randomisation with those fixed values; the wind heading is drawn from
the seed (same for every controller) unless ``--wind-heading`` is given. The
perturbation is stored in the trajectory metadata (``meta["randomization"]``) and
the web viewer draws the wind as an arrow.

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


def make_env(
    kind: str, episode_len: float | None, robust: bool = False, randomization=None, track: str = "circle", laps: int = 2
):
    kwargs = {} if episode_len is None else {"episode_len_sec": episode_len}
    if kind == "race":
        from quadrl.envs import GateRaceEnv

        cls = GateRaceEnv
        kwargs.update(track=track, laps=laps)
    elif kind == "hover":
        from quadrl.envs import HoverEnv, RobustHoverEnv

        cls = RobustHoverEnv if robust else HoverEnv
    elif kind == "waypoint":
        try:
            from quadrl.envs import RobustWaypointEnv, WaypointEnv
        except ImportError as e:
            sys.exit(
                f"error: --env waypoint needs quadrl/envs/waypoint_env.py (WaypointEnv), "
                f"which isn't available in this checkout ({e})."
            )
        cls = RobustWaypointEnv if robust else WaypointEnv
    else:
        raise ValueError(kind)
    if randomization is not None:
        from quadrl.randomization import randomized

        return randomized(cls)(randomization=randomization, **kwargs)
    return cls(**kwargs)


def perturbation_config(args):
    """Fixed-value RandomizationConfig from the CLI flags, or None if none were given."""
    if all(v is None for v in (args.mass, args.wind, args.motor_tau_ms, args.motor_delay_ms)):
        return None
    import numpy as np

    from quadrl.randomization import RandomizationConfig

    fix = lambda v: (v, v)
    kw = {}
    if args.mass is not None:
        kw["mass_scale"] = fix(args.mass)
    if args.wind is not None:
        kw["wind_accel"] = fix(args.wind)
    if args.wind_heading is not None:
        kw["wind_heading"] = fix(float(np.radians(args.wind_heading)))
    if args.motor_tau_ms is not None:
        kw["motor_tau"] = fix(args.motor_tau_ms / 1000)
    if args.motor_delay_ms is not None:
        kw["motor_delay_phys"] = fix(int(round(args.motor_delay_ms * 240 / 1000)))
    return RandomizationConfig(**kw)


def make_pid(name: str | None = None):
    try:
        from quadrl.baselines.pid import PIDController
    except ImportError as e:
        sys.exit(
            f"error: --pid needs quadrl/baselines/pid.py (PIDController), which isn't available in this checkout ({e})."
        )
    return PIDController(name=name)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--model",
        action="append",
        default=[],
        help="PPO .zip to roll out (repeatable). Use NAME=PATH to set the legend label.",
    )
    p.add_argument(
        "--robust-model",
        action="append",
        default=[],
        help="PPO .zip trained in RobustHoverEnv (Phase 3), repeatable, NAME=PATH allowed",
    )
    p.add_argument("--pid", action="store_true", help="also roll out the PID baseline")
    p.add_argument(
        "--pid-robust", action="store_true", help="also roll out the PID clipped to the robust env's +/-25%% authority"
    )
    p.add_argument("--env", choices=["hover", "waypoint", "race"], default="hover", help="task to fly")
    p.add_argument("--track", default="circle", help="--env race: track name (circle, figure8)")
    p.add_argument("--laps", type=int, default=2, help="--env race: number of laps")
    p.add_argument("--seeds", nargs="+", default=["0"], help="e.g. 0 1 2, 0,1,2 or 0-4")
    p.add_argument("--episode-len", type=float, default=None, help="episode length in seconds (env default if omitted)")
    p.add_argument("--max-steps", type=int, default=None, help="cap on control steps per episode")
    p.add_argument("--out", default="results/trajectories", help="output directory")
    p.add_argument("--prefix", default=None, help="file name prefix (default: the env name)")
    g = p.add_argument_group("perturbation (fixed values; omit for the nominal system)")
    g.add_argument("--mass", type=float, default=None, help="mass scale, e.g. 1.1")
    g.add_argument("--wind", type=float, default=None, help="constant wind [m/s^2], e.g. 1.0")
    g.add_argument("--wind-heading", type=float, default=None, help="wind direction [deg] (default: from the seed)")
    g.add_argument("--motor-tau-ms", type=float, default=None, help="first-order motor time constant [ms]")
    g.add_argument("--motor-delay-ms", type=float, default=None, help="motor delay [ms], rounded to 1/240 s")
    args = p.parse_args(argv)

    def ppo(spec):
        name, path = "PPO", spec
        if "=" in spec and not Path(spec).exists():
            name, path = spec.split("=", 1)
        if not Path(path).exists():
            sys.exit(f"error: model not found: {path}")
        return PPOController(path, name=name or "PPO")

    controllers = [(ppo(spec), False) for spec in args.model]
    controllers += [(ppo(spec), True) for spec in args.robust_model]
    if args.env == "race" and (args.pid or args.pid_robust):
        from quadrl.baselines.race_pid import PID_BEST, RacePIDController

        controllers.append((RacePIDController(**PID_BEST, name="PID racer"), True))
    elif args.pid:
        controllers.append((make_pid(), False))
    if args.pid_robust and args.env != "race":
        controllers.append((make_pid("PID ±25%"), True))
    if not controllers:
        p.error("nothing to record: pass --model/--robust-model PATH and/or --pid/--pid-robust")

    cfg = perturbation_config(args)
    envs = {}
    out = Path(args.out)
    prefix = args.prefix or (f"race_{args.track}" if args.env == "race" else args.env)
    if args.env == "race":  # one env for every controller
        controllers = [(c, True) for c, _ in controllers]
    try:
        for ctrl, robust in controllers:
            if robust not in envs:
                envs[robust] = make_env(
                    args.env, args.episode_len, robust=robust, randomization=cfg, track=args.track, laps=args.laps
                )
            env = envs[robust]
            for seed in parse_seeds(args.seeds):
                traj = run_episode(env, ctrl, seed=seed, max_steps=args.max_steps)
                tag = re.sub(r"[^a-z0-9]+", "_", ctrl.name.lower()).strip("_") or "ctrl"
                path = out / f"{prefix}_{tag}_seed{seed}.npz"
                save_trajectory(traj, path)
                m = tracking_metrics(traj)
                if args.env == "race":
                    mt = traj["meta"]
                    print(
                        f"{path}  gates={mt['gates_passed']}/{mt['gates_total']}  finished={mt['finished']}  "
                        f"crashed={mt['crashed']}  lap_times={[round(x, 2) for x in mt['lap_times']]}"
                    )
                    continue
                print(
                    f"{path}  steps={len(traj['t'])}  crashed={m['crashed']}  "
                    f"mean_err={m['mean_err_m']:.3f} m  settle={m['settle_time_s']}"
                )
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    main()
