"""Figures for Phase 2 (gate racing).

    python scripts/plot_race.py --curve-ft results/race_curve_ft.json --curve-scratch results/race_curve_scratch.json

Writes into docs/figures/:

* ``race_learning_curve.png``: lap completion rate and mean return vs training steps
  (fine-tune vs scratch), from ``eval_race.py --select --curve`` (20 episodes per checkpoint);
* ``race_track.png``: top-down view of both tracks with the PPO and PID paths
  (seed 0), plus speed vs time;
* ``race_lap_times.png``: lap times per controller and track (every completed run, dots + mean).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "figures"
COLORS = {"PPO racer": "#257de0", "PPO from scratch": "#f47230", "PID racer": "#00b894", "Hover zero-shot": "#f2a600"}
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
    }
)


def learning_curve(ft: Path, scratch: Path | None, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for path, name in ((ft, "PPO racer"), (scratch, "PPO from scratch")):
        if path is None or not Path(path).exists():
            continue
        rows = [r for r in json.loads(Path(path).read_text()) if r["steps"] > 0]
        x = np.array([r["steps"] for r in rows]) / 1e6
        label = "fine-tuned from hover" if name == "PPO racer" else "from scratch"
        axes[0].plot(x, [100 * r["finish_rate"] for r in rows], "-o", ms=4, lw=2, color=COLORS[name], label=label)
        axes[1].plot(x, [r["return"] for r in rows], "-o", ms=4, lw=2, color=COLORS[name], label=label)
    axes[0].set_title("Races finished (2 laps, both tracks)")
    axes[0].set_ylabel("finished [%]")
    axes[0].set_ylim(-3, 103)
    axes[1].set_title("Mean episode return")
    axes[1].set_ylabel("return")
    for ax in axes:
        ax.set_xlabel("training steps [millions]")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.text(
        0.01,
        0.01,
        "Each point: one checkpoint, 5 episodes per track, deterministic policy, nominal dynamics.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _gate_segment(g):
    c = np.asarray(g["pos"])
    t = np.array([-np.sin(g["yaw"]), np.cos(g["yaw"])])
    h = g["size"] / 2
    return np.array([c[:2] - h * t, c[:2] + h * t])


def track_figure(traj_dir: Path, out: Path, names=("PPO racer", "PID racer")) -> None:
    from quadrl.rollout import load_trajectory

    tracks = ["circle", "figure8"]
    fig = plt.figure(figsize=(11, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1])
    for j, track in enumerate(tracks):
        ax = fig.add_subplot(gs[0, j])
        axv = fig.add_subplot(gs[1, j])
        gates = None
        for name in names:
            slug = name.lower().replace(" ", "_")
            f = traj_dir / f"race_{slug}_{track}.npz"
            if not f.exists():
                continue
            tr = load_trajectory(f)
            gates = tr["meta"]["gates"]
            m = tr["meta"]
            lt = " + ".join(f"{x:.2f}" for x in m["lap_times"])
            lab = f"{name}: {lt} s" if m["finished"] else f"{name}: {m['gates_passed']}/{m['gates_total']} gates"
            ax.plot(tr["pos"][:, 0], tr["pos"][:, 1], lw=1.8, color=COLORS[name], label=lab)
            speed = np.linalg.norm(tr["vel"], axis=1)
            axv.plot(tr["t"], speed, lw=1.8, color=COLORS[name], label=name)
        if gates:
            for k, g in enumerate(gates):
                seg = _gate_segment(g)
                ax.plot(seg[:, 0], seg[:, 1], color=TEXT, lw=4, solid_capstyle="butt", zorder=5)
                c, n = np.asarray(g["pos"][:2]), np.array([np.cos(g["yaw"]), np.sin(g["yaw"])])
                ax.annotate(
                    "",
                    xy=c + 0.16 * n,
                    xytext=c - 0.02 * n,
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1),
                    zorder=6,
                )
                ax.text(
                    *(c * 1.0 + 0.30 * (c / max(np.linalg.norm(c), 1e-6))),
                    f"{k + 1}\n{g['pos'][2]:.2f} m",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=MUTED,
                    zorder=6,
                )
        ax.set_aspect("equal")
        ax.grid(True, axis="both")
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-1.75, 1.75)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"{track}: top view, gates numbered with height")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=8.5)
        axv.set_title(f"{track}: speed")
        axv.set_xlabel("time [s]")
        axv.set_ylabel("speed [m/s]")
        axv.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def lap_times_figure(eval_json: Path, out: Path) -> None:
    data = json.loads(eval_json.read_text())["nominal"]
    tracks = list(data["episodes"])
    names = [n for n in COLORS if any(n in data["episodes"][t] for t in tracks)]
    fig, axes = plt.subplots(1, len(tracks), figsize=(10, 3.6), sharey=False)
    rng = np.random.default_rng(0)
    for ax, track in zip(np.atleast_1d(axes), tracks):
        eps = data["episodes"][track]
        for i, name in enumerate(names):
            if name not in eps:
                continue
            times = [e["race_time"] for e in eps[name] if e["race_time"] is not None]
            n, k = len(eps[name]), len(times)
            if times:
                ax.scatter(i + rng.uniform(-0.12, 0.12, k), times, s=16, color=COLORS[name], alpha=0.75, lw=0)
                ax.plot([i - 0.25, i + 0.25], [np.mean(times)] * 2, color=TEXT, lw=2)
                ax.text(i + 0.3, np.mean(times), f"{np.mean(times):.2f} s", va="center", fontsize=8.5, color=TEXT)
            ax.text(
                i, 0.02, f"finished {k}/{n}", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=MUTED
            )
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=9)
        ax.set_xlim(-0.6, len(names) - 0.2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.12 * (hi - lo), hi)
        ax.set_title(f"{track}: 2-lap race time")
        ax.set_ylabel("race time [s] (lower is faster)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--curve-ft",
        type=Path,
        default=ROOT / "results/race_curve_ft.json",
        help="learning-curve JSON of the fine-tuned racer (eval_race.py --curve)",
    )
    ap.add_argument(
        "--curve-scratch",
        type=Path,
        default=ROOT / "results/race_curve_scratch.json",
        help="learning-curve JSON of the from-scratch racer",
    )
    ap.add_argument(
        "--eval-json", type=Path, default=ROOT / "results/race_eval.json", help="race evaluation JSON (eval_race.py)"
    )
    ap.add_argument("--traj-dir", type=Path, default=ROOT / "results/trajectories", help="trajectory directory")
    args = ap.parse_args(argv)
    FIG.mkdir(parents=True, exist_ok=True)
    if args.curve_ft.exists():
        learning_curve(args.curve_ft, args.curve_scratch, FIG / "race_learning_curve.png")
    track_figure(args.traj_dir, FIG / "race_track.png")
    if args.eval_json.exists():
        lap_times_figure(args.eval_json, FIG / "race_lap_times.png")
    print("wrote figures to", FIG)


if __name__ == "__main__":
    main()
