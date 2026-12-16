"""Figures for the waypoint task (written to docs/figures/).

    python scripts/plot_waypoint.py --ft results/waypoint_ft_<stamp> --scratch results/waypoint_scratch_<stamp>

* waypoint_learning_curve.png: EvalCallback mean return vs steps, fine-tuned vs
  from scratch, with the hover model's zero-shot return as a reference line
  (from results/waypoint_eval.json, written by eval_waypoint.py).
* waypoint_trajectory.png: one representative flight (top-down, altitude,
  distance to the active waypoint): fine-tuned, from scratch and hover zero-shot
  on the same course, from results/trajectories/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quadrl.rollout import load_trajectory

C_FT, C_SCRATCH, C_ZERO = "#257de0", "#f47230", "#00b894"
TEXT, SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
LABEL_BOX = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": SECONDARY,
        "xtick.color": SECONDARY,
        "ytick.color": SECONDARY,
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2,
        "font.size": 10,
        "axes.titlesize": 11,
        "legend.frameon": False,
    }
)


def zero_shot_eval(model_path: Path, n_episodes: int = 30, seed: int = 1000) -> tuple[float, float]:
    """Hover model's (mean return, success rate) under train_waypoint.py's eval protocol."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.evaluation import evaluate_policy

    from quadrl.envs import WaypointEnv

    env = make_vec_env(WaypointEnv, n_envs=1, seed=seed)
    successes = []

    def grab(locals_, _globals):
        if locals_["done"]:
            successes.append(bool(locals_["info"].get("is_success", False)))

    rets, _ = evaluate_policy(
        PPO.load(str(model_path), device="cpu"),
        env,
        n_eval_episodes=n_episodes,
        deterministic=True,
        return_episode_rewards=True,
        callback=grab,
    )
    env.close()
    return float(np.mean(rets)), float(np.mean(successes))


def load_evals(run_dir: Path):
    d = np.load(run_dir / "evaluations.npz")
    return d["timesteps"], d["results"].mean(axis=1), d["successes"].mean(axis=1)


def learning_curve(ft: Path, scratch: Path | None, zero: tuple[float, float] | None, out: Path) -> None:
    fig, (ax_r, ax_s) = plt.subplots(1, 2, figsize=(11, 4.2))
    series = [("Fine-tuned from hover", ft, C_FT)]
    if scratch is not None:
        series.append(("From scratch", scratch, C_SCRATCH))
    xmax = 0
    for label, run, c in series:
        t, r, sr = load_evals(run)
        ax_r.plot(t / 1e3, r, color=c, label=label)
        ax_s.plot(t / 1e3, 100 * sr, color=c, label=label)
        xmax = max(xmax, t.max() / 1e3)
    if zero is not None:
        ax_r.axhline(zero[0], color=C_ZERO, linestyle="--", label="Hover model, zero-shot")
        ax_s.axhline(100 * zero[1], color=C_ZERO, linestyle="--", label="Hover model, zero-shot")
    for ax in (ax_r, ax_s):
        ax.set_xlim(0, xmax * 1.02)
        ax.set_xlabel("Training steps (thousands)")
    ax_r.set_ylabel("Mean eval return")
    ax_r.set_title("Eval return (10 episodes per point)", loc="left")
    ax_s.set_ylabel("Courses completed [%]")
    ax_s.set_ylim(-3, 103)
    ax_s.set_title("Course completion rate", loc="left")
    fig.legend(*ax_r.get_legend_handles_labels(), loc="upper right", ncol=3, bbox_to_anchor=(0.99, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def trajectory_figure(trajs: list[tuple[str, dict, str]], out: Path) -> None:
    """Top-down path (left), altitude and distance-to-waypoint over time (right)."""
    meta = trajs[0][1]["meta"]
    wps = np.asarray(meta["waypoints"])
    r = meta.get("reach_radius", 0.15)
    fig = plt.figure(figsize=(12, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.3], hspace=0.12, wspace=0.18)
    ax_xy = fig.add_subplot(gs[:, 0])
    ax_z = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1], sharex=ax_z)

    # Top-down view.
    for label, tr, c in trajs:
        ax_xy.plot(tr["pos"][:, 0], tr["pos"][:, 1], color=c, label=label)
        if tr["meta"]["crashed"]:
            ax_xy.plot(*tr["pos"][-1, :2], marker="x", color=c, markersize=9, markeredgewidth=2, linestyle="none")
    start = trajs[0][1]["pos"][0]
    ax_xy.plot(*start[:2], marker="s", color=SECONDARY, markersize=7, linestyle="none")
    ax_xy.annotate(
        "start",
        start[:2],
        textcoords="offset points",
        xytext=(-8, -3),
        ha="right",
        va="top",
        color=SECONDARY,
        bbox=LABEL_BOX,
    )
    for i, w in enumerate(wps):
        ax_xy.add_patch(plt.Circle(w[:2], r, fill=False, color=TEXT, linewidth=1, linestyle=":"))
        ax_xy.plot(*w[:2], marker="o", color=TEXT, markersize=4, linestyle="none")
        ax_xy.annotate(
            f"{i + 1}", w[:2], textcoords="offset points", xytext=(9, 7), color=TEXT, fontweight="bold", bbox=LABEL_BOX
        )
    ax_xy.set_aspect("equal")
    ax_xy.set_xlim(-1.35, 1.35)
    ax_xy.set_ylim(-1.35, 1.35)
    ax_xy.set_xlabel("x [m]")
    ax_xy.set_ylabel("y [m]")
    ax_xy.set_title("Top-down view (circles: reach radius, x: crash)", loc="left")

    # Altitude: flown z per policy, and the active waypoint's z for the first policy.
    ref = trajs[0][1]
    ax_z.plot(
        ref["t"],
        ref["target"][:, 2],
        color=TEXT,
        linewidth=1,
        linestyle=":",
        drawstyle="steps-post",
        label="active waypoint z",
    )
    for label, tr, c in trajs:
        ax_z.plot(tr["t"], tr["pos"][:, 2], color=c, label=label)
    ax_z.set_ylabel("altitude z [m]")
    ax_z.set_ylim(0, 1.8)
    ax_z.set_title(f"Altitude and tracking ({trajs[0][0].lower()} waypoint switches dotted)", loc="left")
    ax_z.tick_params(labelbottom=False)

    # Distance to the active waypoint.
    for label, tr, c in trajs:
        ax_d.plot(tr["t"], np.linalg.norm(tr["pos"] - tr["target"], axis=1), color=c, label=label)
    ax_d.axhline(r, color=TEXT, linewidth=1, linestyle=":")
    ax_d.set_ylim(bottom=0)
    ax_d.set_xlim(0, max(tr["t"][-1] for _, tr, _ in trajs) * 1.01)
    ax_d.annotate(
        "reach radius",
        (0, r),
        textcoords="offset points",
        xytext=(3, -3),
        ha="left",
        va="top",
        color=SECONDARY,
        fontsize=8.5,
        bbox=LABEL_BOX,
    )
    ax_d.set_xlabel("time [s]")
    ax_d.set_ylabel("dist. to waypoint [m]")

    switches = np.flatnonzero(np.any(np.diff(ref["target"], axis=0) != 0, axis=1)) + 1
    for ax in (ax_z, ax_d):
        for i in switches:
            ax.axvline(ref["t"][i], color=SECONDARY, linewidth=0.8, linestyle=":")

    handles, labels = ax_z.get_legend_handles_labels()
    order = list(range(1, len(handles))) + [0]
    fig.legend(
        [handles[k] for k in order],
        [labels[k] for k in order],
        loc="upper right",
        ncol=len(handles),
        bbox_to_anchor=(0.99, 0.985),
    )
    fig.suptitle(f"Waypoint course, seed {meta.get('seed')}", x=0.01, y=0.985, ha="left", color=TEXT, fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.1)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ft", type=Path, required=True, help="fine-tune run dir (has evaluations.npz)")
    p.add_argument("--scratch", type=Path, default=None, help="from-scratch run dir")
    p.add_argument(
        "--hover", type=Path, default=Path("models/hover_ppo.zip"), help="hover model for the zero-shot reference line"
    )
    p.add_argument("--summary", type=Path, default=Path("results/waypoint_eval.json"), help="evaluation summary JSON")
    p.add_argument("--traj-dir", type=Path, default=Path("results/trajectories"), help="trajectory directory")
    p.add_argument("--seed", type=int, default=None, help="flight to plot (default: first completed one)")
    p.add_argument("--out", type=Path, default=Path("docs/figures"), help="output directory for the figures")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    summary = json.loads(args.summary.read_text()) if args.summary.exists() else {}
    zero = zero_shot_eval(args.hover) if args.hover.exists() else None
    learning_curve(args.ft, args.scratch, zero, args.out / "waypoint_learning_curve.png")

    seed = args.seed
    if seed is None:
        # A representative completed flight: the one with the median completion time.
        rows = summary.get("waypoint_ppo", {}).get("per_seed", [])
        done = sorted((r["completion_time_s"], i) for i, r in enumerate(rows) if r["complete"])
        seed = done[len(done) // 2][1] if done else 0
    trajs = []
    for label, stem, c in (
        ("Fine-tuned", "waypoint_ppo", C_FT),
        ("From scratch", "scratch", C_SCRATCH),
        ("Hover zero-shot", "hover_zeroshot", C_ZERO),
    ):
        f = args.traj_dir / f"{stem}_seed{seed}.npz"
        if f.exists():
            trajs.append((label, load_trajectory(f), c))
    trajectory_figure(trajs, args.out / "waypoint_trajectory.png")
    print(f"Wrote {args.out}/waypoint_learning_curve.png and waypoint_trajectory.png (seed {seed})")


if __name__ == "__main__":
    main()
