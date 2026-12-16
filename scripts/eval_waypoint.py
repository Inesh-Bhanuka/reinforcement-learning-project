"""Evaluate one or more PPO policies on WaypointEnv over a fixed set of seeds.

Reports per model: waypoints reached / total, course completion rate and time,
mean tracking error to the active waypoint, crash rate. Trajectories are saved
as results/trajectories/<label>_seed<N>.npz (see quadrl.rollout) and a summary
as results/waypoint_eval.json.

    python scripts/eval_waypoint.py                                   # fine-tuned, scratch, hover zero-shot
    python scripts/eval_waypoint.py --model scratch=results/<run>/best_model.zip --seeds 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quadrl.envs import WaypointEnv
from quadrl.rollout import PPOController, run_episode, save_trajectory

DEFAULT_MODELS = [
    "waypoint_ppo=models/waypoint_ppo.zip",
    "scratch=models/waypoint_scratch_ppo.zip",
    "hover_zeroshot=models/hover_ppo.zip",
]


def course_metrics(traj: dict) -> dict:
    meta = traj["meta"]
    dist = np.linalg.norm(traj["pos"] - traj["target"], axis=1)
    f = meta["ctrl_freq"]
    n_wp = len(meta["waypoints"])
    # Time at which the last waypoint was first reached (the final hold is excluded).
    completion = None
    if meta["course_complete"]:
        last = np.asarray(meta["waypoints"][-1])
        on_last = np.all(np.isclose(traj["target"], last), axis=1)
        near = on_last & (dist < meta["reach_radius"])
        completion = float(np.argmax(near) + 1) / f
    return {
        "waypoints_reached": int(meta["waypoints_reached"]),
        "waypoints_total": n_wp,
        "complete": bool(meta["course_complete"]),
        "completion_time_s": completion,
        "mean_err_m": float(dist.mean()),
        "crashed": bool(meta["crashed"]),
        "duration_s": len(dist) / f,
        "return": float(traj["reward"].sum()),
    }


def summarise(rows: list[dict]) -> dict:
    reached = sum(r["waypoints_reached"] for r in rows)
    total = sum(r["waypoints_total"] for r in rows)
    times = [r["completion_time_s"] for r in rows if r["completion_time_s"] is not None]
    return {
        "episodes": len(rows),
        "waypoints_reached": reached,
        "waypoints_total": total,
        "reach_rate": reached / total,
        "completion_rate": float(np.mean([r["complete"] for r in rows])),
        "mean_completion_time_s": float(np.mean(times)) if times else None,
        "mean_err_m": float(np.mean([r["mean_err_m"] for r in rows])),
        "crash_rate": float(np.mean([r["crashed"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="LABEL=PATH",
        help="model to evaluate (repeatable); default: fine-tuned, from scratch, hover zero-shot",
    )
    p.add_argument("--seeds", type=int, default=20, help="evaluate seeds 0..N-1")
    p.add_argument("--mode", choices=["reach", "timed"], default="reach", help="waypoint advance rule")
    p.add_argument("--traj-dir", type=Path, default=Path("results/trajectories"), help="trajectory directory")
    p.add_argument("--summary", type=Path, default=Path("results/waypoint_eval.json"), help="evaluation summary JSON")
    p.add_argument("--gui", action="store_true", help="open the PyBullet viewer")
    args = p.parse_args(argv)

    env = WaypointEnv(mode=args.mode, gui=args.gui)
    summary = {}
    for spec in args.model or DEFAULT_MODELS:
        label, path = spec.split("=", 1)
        ctrl = PPOController(path, name=label)
        rows = []
        for seed in range(args.seeds):
            traj = run_episode(env, ctrl, seed=seed)
            save_trajectory(traj, args.traj_dir / f"{label}_seed{seed}.npz")
            rows.append(course_metrics(traj))
        summary[label] = {"model": path, **summarise(rows), "per_seed": rows}
        s = summary[label]
        t = f"{s['mean_completion_time_s']:.1f} s" if s["mean_completion_time_s"] is not None else "-"
        print(
            f"{label:16s} reached {s['waypoints_reached']:3d}/{s['waypoints_total']:3d} "
            f"({100 * s['reach_rate']:5.1f}%)  complete {100 * s['completion_rate']:5.1f}%  "
            f"time {t:>7s}  err {s['mean_err_m']:.3f} m  crash {100 * s['crash_rate']:5.1f}%"
        )
    env.close()
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2))
    print(f"\nTrajectories in {args.traj_dir}, summary in {args.summary}")


if __name__ == "__main__":
    main()
