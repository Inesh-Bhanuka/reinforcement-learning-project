"""Figure: how smooth are the motor commands, and what does smoothness cost in accuracy?

Left: commanded RPM of one motor (in % of hover RPM) over one nominal hover episode
(same seed / start position) for PPO nominal, PPO robust, PPO smooth and PID +/-25%.
Right: smoothness (mean |delta command| per control step, % hover RPM, log axis) against
steady-state error, on the calm nominal hover (filled, ``--seeds`` episodes) and averaged
over the Phase 3 mass x wind grid (hollow, from ``robustness.py --preset phase3b`` JSON).

    PYTHONPATH=. python scripts/plot_smoothness.py --sweep-json results/robustness_phase3b.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

from quadrl.baselines import PIDController, full_authority
from quadrl.envs import HoverEnv, RobustHoverEnv
from quadrl.plotting import GRID, TEXT, TEXT2, style_axes, use_style
from quadrl.rollout import PPOController, run_episode, tracking_metrics

COLORS = {
    "PPO nominal": "#257de0",
    "PPO robust": "#f47230",
    "PPO smooth": "#00b894",
    "PID ±25%": "#f2a600",
    "PID full": "#6a4ce2",
}
TRACED = ["PPO nominal", "PPO robust", "PPO smooth", "PID ±25%"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nominal-model", default="models/hover_ppo.zip", help="nominal PPO hover policy")
    ap.add_argument("--robust-model", default="models/hover_robust_ppo.zip", help="robust PPO hover policy")
    ap.add_argument("--smooth-model", default="models/hover_smooth_ppo.zip", help="smoothness-shaped PPO hover policy")
    ap.add_argument(
        "--sweep-json",
        default="results/robustness_phase3b.json",
        help="phase3b sweep results (robustness.py --preset phase3b)",
    )
    ap.add_argument("--seeds", type=int, default=20, help="nominal hover episodes per controller")
    ap.add_argument("--trace-seed", type=int, default=0, help="seed of the episode shown in the motor-command traces")
    ap.add_argument("--trace-sec", type=float, default=6.0, help="seconds of motor commands to show")
    ap.add_argument("--episode-len", type=float, default=15.0, help="episode length [s]")
    ap.add_argument("--out", default="docs/figures/smoothness_comparison.png", help="output figure")
    args = ap.parse_args(argv)

    specs = {
        "PPO nominal": (HoverEnv, lambda: PPOController(args.nominal_model, name="PPO nominal")),
        "PPO robust": (RobustHoverEnv, lambda: PPOController(args.robust_model, name="PPO robust")),
        "PPO smooth": (RobustHoverEnv, lambda: PPOController(args.smooth_model, name="PPO smooth")),
        "PID ±25%": (RobustHoverEnv, lambda: PIDController(clip=True, name="PID ±25%")),
        "PID full": (full_authority(RobustHoverEnv), lambda: PIDController(clip=False, name="PID full")),
    }
    traces, nominal = {}, {}
    for name, (env_cls, make) in specs.items():
        env, ctrl = env_cls(episode_len_sec=args.episode_len), make()
        ms = []
        for s in range(args.seeds):
            traj = run_episode(env, ctrl, seed=s)
            if s == args.trace_seed:
                traces[name] = (traj["t"], traj["action"] * env.ACTION_SCALE * 100)
            m = tracking_metrics(traj)
            m["smooth_pct"] = m["action_smoothness"] * env.ACTION_SCALE * 100
            ms.append(m)
        env.close()
        ok = [m for m in ms if not m["crashed"]]
        nominal[name] = (np.mean([m["smooth_pct"] for m in ok]), np.mean([m["mean_err_m"] for m in ok]) * 100)
        print(f"{name}: nominal smoothness {nominal[name][0]:.2f} %RPM/step, error {nominal[name][1]:.2f} cm")
    grid = {}
    if args.sweep_json and Path(args.sweep_json).exists():
        rows = json.loads(Path(args.sweep_json).read_text())
        for name in specs:
            cells = [
                r
                for r in rows
                if r["controller"] == name
                and r.get("motor_tau_ms", 0) == 0
                and r.get("motor_delay_phys", 0) == 0
                and r.get("motor_delay_steps", 0) == 0
            ]
            rs = [r for r in cells if r.get("smooth_pct") is not None]  # cells where not every episode crashed
            if rs:
                grid[name] = (
                    np.mean([r["smooth_pct"] for r in rs]),
                    np.mean([r["ss_err_cm"] for r in rs]),
                    np.mean([r["crash_rate"] for r in cells]),
                )

    use_style()
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(len(TRACED), 2, width_ratios=[1.45, 1], hspace=0.35, wspace=0.22)
    lim = max(np.abs(traces[n][1][:, 0]).max() for n in TRACED) * 1.08
    for i, name in enumerate(TRACED):
        ax = fig.add_subplot(gs[i, 0])
        t, u = traces[name]
        k = t <= args.trace_sec
        ax.plot(t[k], u[k, 0], color=COLORS[name], lw=1.3)
        ax.set_ylim(-lim, lim)
        ax.set_xlim(0, args.trace_sec)
        ax.axhline(0, color=TEXT2, lw=0.6)
        sm = np.abs(np.diff(u[:, 0])).mean()
        hz = "30 Hz" if name == "PPO nominal" else "48 Hz"
        ax.set_title(
            f"{name} ({hz}):  mean |Δ| = {sm:.2f}% hover RPM per step", color=TEXT, fontsize=9.5, loc="left", pad=3
        )
        ax.set_ylabel("% hover RPM", fontsize=9)
        style_axes(ax)
        if i < len(TRACED) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("time [s]")
    fig.text(
        0.07,
        0.915,
        f"Motor 1 command, nominal hover from the same start (seed {args.trace_seed})",
        color=TEXT,
        fontsize=11.5,
        ha="left",
        va="bottom",
    )

    ax = fig.add_subplot(gs[:, 1])
    for name in specs:
        c = COLORS[name]
        x, y = nominal[name]
        ax.scatter([x], [y], s=70, color=c, edgecolor="white", lw=1, zorder=3)
        if name in grid:
            gx, gy, _ = grid[name]
            ax.scatter([gx], [gy], s=70, facecolor="white", edgecolor=c, lw=2, zorder=3)
            ax.plot([x, gx], [y, gy], color=c, lw=1, alpha=0.5, zorder=2)
            if grid[name][2] > 0:
                right = name == "PPO nominal"
                ax.annotate(
                    f"{100 * grid[name][2]:.1f}% crashed\n(error of survivors)",
                    (gx, gy),
                    xytext=(9 if right else -9, 0),
                    textcoords="offset points",
                    fontsize=8,
                    color=TEXT2,
                    va="center",
                    ha="left" if right else "right",
                )
    ax.set_xscale("log")
    ax.set_yscale("log")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]))
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20]))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_xlabel("command roughness: mean |Δcommand| per step [% hover RPM, log]")
    ax.set_ylabel("steady-state mean error [cm, log]")
    ax.set_title("Smoothness vs accuracy (lower left is better)", color=TEXT, fontsize=11.5, loc="left", pad=12)
    style_axes(ax)
    handles = [Line2D([], [], ls="", marker="o", ms=8, color=COLORS[n], label=n) for n in specs]
    handles += [
        Line2D([], [], ls="", marker="o", ms=8, color=TEXT2, label=f"nominal hover ({args.seeds} seeds)"),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=8,
            markerfacecolor="white",
            markeredgecolor=TEXT2,
            mew=2,
            label="mass × wind grid average",
        ),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower right")
    fig.savefig(args.out, dpi=150, facecolor="white", bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
