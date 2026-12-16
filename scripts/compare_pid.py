"""PPO vs. a classical PID baseline on the hover task.

Runs three controllers on the same seeds (same start positions):

* PPO                   the trained policy (models/hover_ppo.zip)
* PID                   DSL cascaded PID, clipped to the RL action space (+/-5% RPM)
* PID (full authority)  the same PID with the motors' full 0..MAX_RPM range

and, as a reference row in the table only, the *naive* clipped PID (no
setpoint limiting), to show why the reference governor is needed.

    PYTHONPATH=. python scripts/compare_pid.py --seeds 20

With ``--robust-model models/hover_robust_ppo.zip`` (Phase 3) two more rows are
added, still on the nominal (unperturbed) hover: the domain-randomised PPO in
``RobustHoverEnv`` (+/-25% RPM, 48 Hz, error-integral observation) and the PID
clipped to that same +/-25% authority. This shows what robustness costs in
nominal accuracy and settle time. The table is then written to
results/pid_comparison_phase3.md (the figure stays the Phase 1 three-way plot).

``--smooth-model models/hover_smooth_ppo.zip`` (needs ``--robust-model``) adds the
smoothness-shaped policy as a third Phase 3 row ("PPO smooth") and a column with the
smoothness in % of hover RPM; the table goes to results/pid_comparison_phase3b.md.

Outputs: results/pid_comparison.md, results/pid_comparison.png and
results/trajectories/hover_{ppo,pid,pid_full}_seed{N}.npz.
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

from quadrl.baselines import FullAuthorityHoverEnv, PIDController
from quadrl.envs import HoverEnv, RobustHoverEnv
from quadrl.rollout import PPOController, run_episode, save_trajectory, tracking_metrics

# Fixed series colours and text inks (project style).
COLORS = {"PPO": "#257de0", "PID": "#f47230", "PID (full authority)": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def fmt(values, scale=1.0, digits=1) -> str:
    v = np.asarray([x for x in values if x is not None], dtype=float) * scale
    if len(v) == 0:
        return "n/a"
    return f"{v.mean():.{digits}f} ± {v.std():.{digits}f}"


def summary_row(name: str, metrics: list[dict], pct: bool = False) -> str:
    n = len(metrics)
    ok = [m for m in metrics if not m["crashed"]]
    settled = [m["settle_time_s"] for m in ok if m["settle_time_s"] is not None]
    settle = fmt(settled, digits=2) + ("" if len(settled) == n else f" ({len(settled)}/{n} settled)")
    return (
        f"| {name} | {settle} | {fmt([m['mean_err_m'] for m in ok], 100, 2)} "
        f"| {fmt([m['rms_err_m'] for m in ok], 100, 2)} | {fmt([m['max_tilt_deg'] for m in ok])} "
        f"| {100 * (n - len(ok)) / n:.0f}% ({n - len(ok)}/{n}) "
        f"| {fmt([m['action_smoothness'] for m in ok], digits=3)} |"
        + (f" {fmt([m['action_smoothness'] * 5 for m in ok], digits=2)} |" if pct else "")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/hover_ppo.zip")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--episode-len", type=float, default=15.0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--robust-model", default=None, help="also evaluate this RobustHoverEnv PPO policy (Phase 3)")
    ap.add_argument(
        "--smooth-model", default=None, help="with --robust-model: also evaluate the smoothness-shaped policy"
    )
    ap.add_argument("--json", default=None, help="also write the per-episode metrics of every controller here")
    args = ap.parse_args()
    out = Path(args.out)
    seeds = list(range(args.seeds))

    runs = [  # (label, file tag, env class, controller)
        ("PPO", "ppo", HoverEnv, PPOController(args.model)),
        ("PID", "pid", HoverEnv, PIDController(clip=True)),
        ("PID (full authority)", "pid_full", FullAuthorityHoverEnv, PIDController(clip=False)),
        (
            "PID, clipped, no setpoint limit",
            None,
            HoverEnv,
            PIDController(clip=True, max_setpoint_dist=None, name="PID naive"),
        ),
    ]
    if args.robust_model:
        runs += [
            (
                "PPO robust (±25% RPM, 48 Hz, integral obs)",
                "ppo_robust",
                RobustHoverEnv,
                PPOController(args.robust_model, name="PPO robust"),
            ),
            ("PID, clipped to ±25% RPM (48 Hz)", "pid25", RobustHoverEnv, PIDController(clip=True, name="PID ±25%")),
        ]
        if args.smooth_model:
            runs.insert(
                -1,
                (
                    "PPO smooth (robust + smoothness shaping)",
                    "ppo_smooth",
                    RobustHoverEnv,
                    PPOController(args.smooth_model, name="PPO smooth"),
                ),
            )
    trajs: dict[str, list[dict]] = {}
    for label, tag, env_cls, ctrl in runs:
        env = env_cls(episode_len_sec=args.episode_len)
        trajs[label] = []
        for seed in seeds:
            traj = run_episode(env, ctrl, seed=seed)
            trajs[label].append(traj)
            if tag:
                save_trajectory(traj, out / "trajectories" / f"hover_{tag}_seed{seed}.npz")
        env.close()
        print(f"{label}: done")
    metrics = {k: [tracking_metrics(t) for t in v] for k, v in trajs.items()}
    # Express action smoothness in HoverEnv units (5% of hover RPM) for every env.
    for label, _, env_cls, _ in runs:
        if env_cls is RobustHoverEnv:
            for m in metrics[label]:
                m["action_smoothness"] *= 0.25 / 0.05

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(metrics, indent=1, default=float))

    # ------------------------------------------------------------------ table
    lines = [
        f"PPO vs. PID on `HoverEnv`: {len(seeds)} seeds (same start positions), "
        f"{args.episode_len:.0f} s episodes, mean ± std over episodes.",
        "",
        "| Controller | Settle time [s] | Steady-state mean error [cm] | RMS error [cm] "
        "| Max tilt [deg] | Crash rate | Action smoothness |"
        + (" Smoothness [% hover RPM] |" if args.smooth_model else ""),
        "|---|---|---|---|---|---|---|" + ("---|" if args.smooth_model else ""),
        *(summary_row(k, v, bool(args.smooth_model)) for k, v in metrics.items()),
        "",
        "- *Settle time*: first time after which the drone stays within 10 cm of the target.",
        "- *Steady-state error*: distance to target after the first 3 s (mean and RMS); "
        "error, tilt and smoothness are over episodes that did not crash.",
        "- *Action smoothness*: mean |Δaction| per control step, in HoverEnv units "
        "(1 = 5% of hover RPM), so it is comparable across controllers"
        + (
            " (rows in RobustHoverEnv are converted: ×5, and they take 48 instead of 30 steps per second)."
            if args.robust_model
            else "."
        ),
        "- *PID* is clipped to the RL agent's ±5% RPM band and uses a 0.1 m reference governor "
        "(setpoint moved towards the target at most 0.1 m ahead of the drone); the last row is the "
        "same clipped PID without it.",
    ]
    table = "\n".join(lines)
    print("\n" + table)
    out.mkdir(parents=True, exist_ok=True)
    if args.robust_model:
        name = "pid_comparison_phase3b.md" if args.smooth_model else "pid_comparison_phase3.md"
        (out / name).write_text(table + "\n")
        print(f"\nwrote {out / name}")
        return
    (out / "pid_comparison.md").write_text(table + "\n")

    # ----------------------------------------------------------------- figure
    plot_labels = list(COLORS)
    # Representative seed: median start distance among seeds where nobody crashed.
    ok_seeds = [i for i in seeds if not any(metrics[k][i]["crashed"] for k in plot_labels)] or seeds
    d0 = {i: np.linalg.norm(trajs["PPO"][i]["pos"][0] - trajs["PPO"][i]["target"][0]) for i in ok_seeds}
    rep = sorted(ok_seeds, key=lambda i: d0[i])[len(ok_seeds) // 2]

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for label in plot_labels:
        t = trajs[label][rep]
        dist = np.linalg.norm(t["pos"] - t["target"], axis=1)
        ax1.plot(t["t"], dist, color=COLORS[label], lw=2, label=label)
    ax1.axhline(0.1, color=TEXT2, lw=1, ls=(0, (4, 3)))
    ax1.text(args.episode_len, 0.1, "10 cm settle band", color=TEXT2, fontsize=8, ha="right", va="bottom")
    ax1.set_xlim(0, args.episode_len)
    ax1.set_ylim(bottom=0)
    ax1.set_xlabel("time [s]")
    ax1.set_ylabel("distance to target [m]")
    ax1.set_title(f"Hover from the same start (seed {rep})", color=TEXT, fontsize=11, loc="left")
    style_axes(ax1)
    ax1.legend(frameon=False, fontsize=9, labelcolor=TEXT)

    rng = np.random.default_rng(0)
    for x, label in enumerate(plot_labels):
        errs = np.array([m["mean_err_m"] for m in metrics[label] if not m["crashed"]]) * 100
        if len(errs) == 0:
            continue
        ax2.boxplot(
            errs,
            positions=[x],
            widths=0.5,
            showfliers=False,
            medianprops={"color": TEXT, "lw": 1.5},
            boxprops={"color": TEXT2},
            whiskerprops={"color": TEXT2},
            capprops={"color": TEXT2},
        )
        ax2.scatter(
            x + rng.uniform(-0.15, 0.15, len(errs)),
            errs,
            s=22,
            color=COLORS[label],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
            label=label,
        )
    ax2.set_yscale("log")
    ax2.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.3, 0.5, 1, 2, 3]))
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xticks(range(len(plot_labels)), ["PPO", "PID", "PID\n(full authority)"])
    ax2.set_ylabel("steady-state mean error [cm, log]")
    ax2.set_title(f"Error over {len(seeds)} seeds", color=TEXT, fontsize=11, loc="left")
    style_axes(ax2)
    fig.tight_layout()
    fig.savefig(out / "pid_comparison.png", dpi=150, facecolor="white")
    print(f"\nwrote {out / 'pid_comparison.md'}, {out / 'pid_comparison.png'} (plot seed {rep})")


if __name__ == "__main__":
    main()
