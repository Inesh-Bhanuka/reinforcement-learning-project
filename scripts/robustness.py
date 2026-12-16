"""Robustness sweep: mass mismatch x constant wind, PPO vs. PID.

Each cell of the grid runs the same seeds (same start positions, same wind
heading per seed) with a fixed mass scale and a fixed wind strength:

* mass scale  {0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2} x the URDF mass (27 g),
  inertia scaled with it; the controllers are *not* told (both still trim
  around the nominal hover RPM / weight). 0.95 and 1.05 are included because
  the RL action space only spans 0.90-1.10x hover thrust, so +/-10% is already
  at the edge of what the actuators can do;
* wind        a constant horizontal force of 0, 0.0135, 0.027 and 0.0405 N, i.e.
  0, 0.5, 1.0 and 1.5 m/s^2 on a 27 g Crazyflie (0.0, 2.9, 5.8 and 8.7 deg of
  steady tilt to hold position), blowing in a random horizontal direction drawn
  per seed. No gusts, so cells differ only by the swept parameters.

A second, smaller sweep varies motor delay (0-3 control steps of 33 ms) at
nominal mass and no wind.

Controllers: PPO, PID clipped to the RL agent's +/-5% RPM band (the fair
comparison) and, for reference, PID with full motor authority.

    PYTHONPATH=. python scripts/robustness.py --seeds 10 --workers 2            # Phase 1 (default)
    PYTHONPATH=. python scripts/robustness.py --preset phase3 --seeds 10 --workers 4

Phase 1 outputs: results/robustness.{md,png,json}.

``--preset phase3`` (Phase 3) uses the same mass x wind grid with

* PPO nominal       models/hover_ppo.zip in HoverEnv (+/-5% RPM, 30 Hz)
* PPO robust        models/hover_robust_ppo.zip in RobustHoverEnv (+/-25% RPM, 48 Hz,
                    error-integral observation), trained with domain randomisation
* PPO robust, no integral (ablation, if models/hover_robust_noint_ppo.zip exists)
* PID +/-5%         the Phase 1 clipped PID (HoverEnv, 30 Hz)
* PID +/-25%        the same PID clipped to the robust env's authority (48 Hz)
* PID full          the PID with the motors' full 0..MAX_RPM range (48 Hz)

and replaces the control-step delay sweep with a motor-dynamics sweep at
physics-step resolution (nominal mass, no wind): first-order motor lag
tau in {0, 10, 20, 30, 50} ms, and pure delay in {0, 1, 2, 4, 8} physics steps
(0, 4, 8, 17, 33 ms). Outputs: results/robustness_phase3.{md,png,json} and
results/robustness_phase3_motor.png.

``--preset phase3b`` (smoothness follow-up, docs/smoothness_notes.md) runs the same two sweeps for

* PPO nominal, PPO robust, PID +/-25%, PID full   as in phase3
* PPO smooth        models/hover_smooth_ppo.zip in RobustHoverEnv, trained with the smoothness /
                    precision shaping (``train_robust.py --smooth``)

and adds action smoothness (mean |delta command| per control step, in % of hover RPM) to the
tables and figures. Outputs: results/robustness_phase3b.{md,png,json} and
results/robustness_phase3b_motor.png.
"""

from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from quadrl.baselines import FullAuthorityHoverEnv, PIDController, full_authority
from quadrl.envs import HoverEnv, RobustHoverEnv
from quadrl.plotting import TEXT, TEXT2, style_axes, use_style
from quadrl.randomization import RandomizationConfig, randomized
from quadrl.rollout import PPOController, run_episode, tracking_metrics

MASS_SCALES = [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
WIND_ACCELS = [0.0, 0.5, 1.0, 1.5]  # m/s^2; force = accel * 0.027 kg
DELAYS = [0, 1, 2, 3]  # Phase 1: control steps (33 ms each)
MOTOR_TAUS_MS = [0, 10, 20, 30, 50]  # Phase 3: first-order motor lag
MOTOR_DELAYS_PHYS = [0, 1, 2, 4, 8]  # Phase 3: pure delay in physics steps (1/240 s)

# Sequential single-hue blue ramp (light -> dark).
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

_MODEL_PATH = "models/hover_ppo.zip"
ROBUST_MODEL = "models/hover_robust_ppo.zip"
NOINT_MODEL = "models/hover_robust_noint_ppo.zip"
SMOOTH_MODEL = "models/hover_smooth_ppo.zip"


def _set_model_paths(nominal: str, smooth: str) -> None:
    """Pool initializer: Windows starts workers with spawn, so they do not inherit main()'s globals."""
    global _MODEL_PATH, SMOOTH_MODEL
    _MODEL_PATH, SMOOTH_MODEL = nominal, smooth


# name -> (env class, env kwargs, controller factory)
SPECS = {
    # Phase 1 names (kept so --preset phase1 reproduces robustness.md exactly)
    "PPO": (HoverEnv, {}, lambda: PPOController(_MODEL_PATH)),
    "PID": (HoverEnv, {}, lambda: PIDController(clip=True)),
    "PID (full authority)": (FullAuthorityHoverEnv, {}, lambda: PIDController(clip=False)),
    # Phase 3
    "PPO nominal": (HoverEnv, {}, lambda: PPOController(_MODEL_PATH, name="PPO nominal")),
    "PPO robust": (RobustHoverEnv, {}, lambda: PPOController(ROBUST_MODEL, name="PPO robust")),
    "PPO robust, no integral": (
        RobustHoverEnv,
        {"integral_obs": False},
        lambda: PPOController(NOINT_MODEL, name="PPO robust, no integral"),
    ),
    "PPO smooth": (RobustHoverEnv, {}, lambda: PPOController(SMOOTH_MODEL, name="PPO smooth")),
    "PID ±5%": (HoverEnv, {}, lambda: PIDController(clip=True, name="PID ±5%")),
    "PID ±25%": (RobustHoverEnv, {}, lambda: PIDController(clip=True, name="PID ±25%")),
    "PID full": (full_authority(RobustHoverEnv), {}, lambda: PIDController(clip=False, name="PID full")),
}
COLORS = {
    "PPO nominal": "#257de0",
    "PPO robust": "#f47230",
    "PID ±5%": "#00b894",
    "PID ±25%": "#f2a600",
    "PID full": "#6a4ce2",
    "PPO robust, no integral": "#999999",
    "PPO smooth": "#00b894",  # only in phase3b, which leaves out "PID ±5%" (same colour)
}
PRESETS = {
    "phase1": ["PPO", "PID", "PID (full authority)"],
    "phase3": ["PPO nominal", "PPO robust", "PPO robust, no integral", "PID ±5%", "PID ±25%", "PID full"],
    "phase3b": ["PPO nominal", "PPO robust", "PPO smooth", "PID ±25%", "PID full"],
}
CONTROLLERS = PRESETS["phase1"]


def make(controller: str, cfg: RandomizationConfig, episode_len: float):
    env_cls, kwargs, ctrl = SPECS[controller]
    return randomized(env_cls)(randomization=cfg, episode_len_sec=episode_len, **kwargs), ctrl()


def run_cell(job) -> dict:
    controller, mass, wind, delay, seeds, episode_len, tau_ms, delay_phys = job
    cfg = RandomizationConfig(
        mass_scale=(mass, mass),
        wind_accel=(wind, wind),
        motor_delay_steps=(delay, delay),
        motor_tau=(tau_ms / 1000, tau_ms / 1000),
        motor_delay_phys=(delay_phys, delay_phys),
    )
    env, ctrl = make(controller, cfg, episode_len)
    ms = [tracking_metrics(run_episode(env, ctrl, seed=s)) for s in seeds]
    action_scale = env.ACTION_SCALE
    env.close()
    ok = [m["mean_err_m"] for m in ms if not m["crashed"]]
    settle = [m["settle_time_s"] for m in ms if not m["crashed"] and m["settle_time_s"] is not None]
    return {
        "controller": controller,
        "mass_scale": mass,
        "wind_accel": wind,
        "motor_delay_steps": delay,
        "motor_tau_ms": tau_ms,
        "motor_delay_phys": delay_phys,
        "n": len(ms),
        "crash_rate": float(np.mean([m["crashed"] for m in ms])),
        "ss_err_cm": float(np.mean(ok) * 100) if ok else None,
        "ss_err_cm_std": float(np.std(ok) * 100) if ok else None,
        "settle_s": float(np.mean(settle)) if settle else None,
        # mean |delta command| per control step in % of hover RPM (episodes that did not crash)
        "smooth_pct": float(np.mean([m["action_smoothness"] for m in ms if not m["crashed"]]) * action_scale * 100)
        if ok
        else None,
    }


def nominal_motor(r) -> bool:
    return r["motor_delay_steps"] == 0 and r.get("motor_tau_ms", 0) == 0 and r.get("motor_delay_phys", 0) == 0


def grid(results, controller, key):
    g = np.full((len(MASS_SCALES), len(WIND_ACCELS)), np.nan)
    for r in results:
        if r["controller"] == controller and nominal_motor(r):
            v = r[key]
            g[MASS_SCALES.index(r["mass_scale"]), WIND_ACCELS.index(r["wind_accel"])] = np.nan if v is None else v
    return g


def grid_tables(results, controllers, smooth: bool = False) -> list[str]:
    out = []
    tables = [
        ("crash_rate", "Crash rate", lambda v: "–" if np.isnan(v) else f"{100 * v:.0f}%"),
        (
            "ss_err_cm",
            "Steady-state mean error [cm] (episodes that did not crash; – = all crashed)",
            lambda v: "–" if np.isnan(v) else f"{v:.1f}",
        ),
    ]
    if smooth:
        tables.append(
            (
                "smooth_pct",
                "Action smoothness: mean |Δcommand| per control step [% hover RPM]",
                lambda v: "–" if np.isnan(v) else f"{v:.2f}",
            )
        )
    for key, title, f in tables:
        out += [f"### {title}", ""]
        for c in controllers:
            g = grid(results, c, key)
            out += [
                f"**{c}**",
                "",
                "| mass \\ wind [m/s²] | " + " | ".join(f"{w:g}" for w in WIND_ACCELS) + " |",
                "|---" * (len(WIND_ACCELS) + 1) + "|",
            ]
            out += [f"| {m:g}× | " + " | ".join(f(v) for v in g[i]) + " |" for i, m in enumerate(MASS_SCALES)]
            out.append("")
    return out


def markdown(results, delay_results, n_seeds, episode_len, controllers=None) -> str:
    controllers = controllers or CONTROLLERS
    out = [
        f"Robustness of hover control to model mismatch: {n_seeds} seeds per cell, {episode_len:.0f} s episodes. "
        "Wind is a constant horizontal force (0.5 m/s² ≙ 0.0135 N on the 27 g Crazyflie) in a random "
        "direction per seed; the controllers are not told the true mass.",
        "",
    ]
    out += grid_tables(results, controllers)
    out += [
        "### Motor delay (nominal mass, no wind)",
        "",
        "| Controller | " + " | ".join(f"{d} step{'s' if d != 1 else ''} ({d * 33} ms)" for d in DELAYS) + " |",
        "|---" * (len(DELAYS) + 1) + "|",
    ]
    for c in controllers:
        cells = []
        for d in DELAYS:
            r = next(r for r in delay_results if r["controller"] == c and r["motor_delay_steps"] == d)
            err = "–" if r["ss_err_cm"] is None else f"{r['ss_err_cm']:.1f} cm"
            cells.append(f"{100 * r['crash_rate']:.0f}% crash, {err}")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    out += [
        "",
        "Thrust headroom: the RL action space (and the clipped PID) can only command ±5% RPM, i.e. "
        "0.90–1.10× hover thrust, so with ±10% mass there is almost no margin left and at 0.8× / 1.2× "
        "the drone physically cannot hold altitude (it climbs out of the arena or sinks to the ground).",
    ]
    return "\n".join(out) + "\n"


def _motor_cell(r, smooth: bool = False) -> str:
    err = "–" if r["ss_err_cm"] is None else f"{r['ss_err_cm']:.1f} cm"
    if smooth:
        sm = "–" if r.get("smooth_pct") is None else f"{r['smooth_pct']:.2f}%"
        return f"{100 * r['crash_rate']:.0f}% / {err} / {sm}"
    return f"{100 * r['crash_rate']:.0f}% / {err}"


def summary_table(results, controllers) -> list[str]:
    """One row per controller over the whole mass x wind grid (nominal motors)."""
    any_star = False
    out = [
        "### Summary over the mass × wind grid",
        "",
        "| Controller | Crash rate | Cells with no crash | Mean error over cells [cm] | Worst cell [cm] "
        "| Smoothness [% hover RPM / step] |",
        "|---|---|---|---|---|---|",
    ]
    for c in controllers:
        crash, err, sm = (grid(results, c, k) for k in ("crash_rate", "ss_err_cm", "smooth_pct"))
        star = "*" if np.nanmax(crash) > 0 else ""
        any_star = any_star or bool(star)
        out.append(
            f"| {c} | {100 * np.nanmean(crash):.1f}% | {int((crash == 0).sum())} / {crash.size} "
            f"| {np.nanmean(err):.1f}{star} | {np.nanmax(err):.1f}{star} | {np.nanmean(sm):.2f} |"
        )
    out += ["", "\\* averaged over episodes that did not crash only.", ""] if any_star else [""]
    return out


def markdown_phase3(results, motor_results, controllers, n_seeds, episode_len, smooth: bool = False) -> str:
    out = [
        f"Phase 3 robustness sweep: {n_seeds} seeds per cell, {episode_len:.0f} s episodes, same seeds (start "
        "positions, wind headings) for every controller. Wind is a constant horizontal force (0.5 m/s² ≙ 0.0135 N "
        "on the 27 g Crazyflie) in a random direction per seed, no gusts; the controllers are not told the true "
        "mass or wind. Motor dynamics are nominal (instant, no delay) in the mass × wind grid.",
        "",
        "Controllers: *PPO nominal* = Phase 1 policy (HoverEnv, ±5% RPM, 30 Hz); *PPO robust* = domain-randomised "
        "policy (RobustHoverEnv, ±25% RPM, 48 Hz, error-integral observation); *PPO robust, no integral* = "
        "ablation, same training without the integral observation; *PID ±5%* = Phase 1 clipped PID (30 Hz); "
        "*PID ±25%* = the same PID clipped to the robust env's authority (48 Hz); *PID full* = PID with the "
        "motors' full 0–MAX_RPM range (48 Hz). Both clipped PIDs use the 0.1 m reference governor."
        + (
            " *PPO smooth* = the robust setup trained from scratch with action-rate, jerk, attitude and precision "
            "reward terms (docs/smoothness_notes.md). Smoothness = mean |Δcommand| per control step in % of hover "
            "RPM (episodes that did not crash); note PPO nominal steps at 30 Hz, the others at 48 Hz."
            if smooth
            else ""
        ),
        "",
    ]
    if smooth:
        out += summary_table(results, controllers)
    out += grid_tables(results, controllers, smooth)
    for title, key, values, unit in [
        ("Motor lag: first-order time constant τ (nominal mass, no wind)", "motor_tau_ms", MOTOR_TAUS_MS, "ms"),
        (
            "Motor delay: pure delay in physics steps of 4.2 ms (nominal mass, no wind)",
            "motor_delay_phys",
            MOTOR_DELAYS_PHYS,
            None,
        ),
    ]:
        out += [
            f"### {title}",
            "",
            "Each cell: crash rate / steady-state mean error" + (" / smoothness." if smooth else "."),
            "",
        ]
        heads = [f"τ = {v} ms" if unit else f"{v} ({v * 1000 / 240:.0f} ms)" for v in values]
        out += ["| Controller | " + " | ".join(heads) + " |", "|---" * (len(values) + 1) + "|"]
        other = "motor_delay_phys" if key == "motor_tau_ms" else "motor_tau_ms"
        for c in controllers:
            cells = []
            for v in values:
                r = next((r for r in motor_results if r["controller"] == c and r[key] == v and r[other] == 0), None)
                cells.append("n/a" if r is None else _motor_cell(r, smooth))
            out.append(f"| {c} | " + " | ".join(cells) + " |")
        out.append("")
    out += [
        "Thrust headroom: ±5% RPM is 0.90–1.10× hover thrust, so the Phase 1 controllers cannot hold "
        "altitude beyond about ±10% mass; ±25% RPM is 0.56–1.56× hover thrust."
    ]
    return "\n".join(out) + "\n"


def heatmap(ax, g, vmax, fmt, title):
    ax.imshow(np.nan_to_num(g, nan=0.0), cmap=BLUES, vmin=0, vmax=vmax, aspect="auto", origin="lower")
    for i, j in itertools.product(range(g.shape[0]), range(g.shape[1])):
        v = g[i, j]
        if np.isnan(v):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#f3f3f3", edgecolor="white", lw=2))
            ax.text(j, i, "all\ncrashed", ha="center", va="center", fontsize=7, color=TEXT2)
            continue
        dark = min(v, vmax) / vmax > 0.55
        ax.text(j, i, fmt(v), ha="center", va="center", fontsize=9, color="white" if dark else TEXT)
    ax.set_xticks(range(len(WIND_ACCELS)), [f"{w:g}" for w in WIND_ACCELS])
    ax.set_yticks(range(len(MASS_SCALES)), [f"{m:g}×" for m in MASS_SCALES])
    ax.set_xticks(np.arange(-0.5, len(WIND_ACCELS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MASS_SCALES)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, colors=TEXT2, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=TEXT, fontsize=10.5, loc="left")


def heatmap_figure(sweep, controllers, n_seeds, path, err_vmax=None, smooth: bool = False):
    use_style()
    n = len(controllers)
    nrows = 3 if smooth else 2
    fig, axes = plt.subplots(nrows, n, figsize=(4 * n, 4.5 * nrows), sharex=True, sharey=True, squeeze=False)
    err_max = err_vmax or np.nanmax([grid(sweep, c, "ss_err_cm") for c in controllers])
    for k, c in enumerate(controllers):
        heatmap(axes[0, k], 100 * grid(sweep, c, "crash_rate"), 100, lambda v: f"{v:.0f}%", f"{c}: crash rate")
        heatmap(axes[1, k], grid(sweep, c, "ss_err_cm"), err_max, lambda v: f"{v:.1f}", f"{c}: steady-state error [cm]")
        if smooth:
            sm_max = np.nanmax([grid(sweep, c2, "smooth_pct") for c2 in controllers])
            heatmap(
                axes[2, k],
                grid(sweep, c, "smooth_pct"),
                sm_max,
                lambda v: f"{v:.1f}" if v >= 1 else f"{v:.2f}",
                f"{c}: |Δcmd| [% hover RPM/step]",
            )
    for ax in axes[-1]:
        ax.set_xlabel("wind [m/s²]  (×0.027 kg = N)", color=TEXT, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("mass scale", color=TEXT, fontsize=9)
    fig.suptitle(
        f"Hover under mass mismatch and constant wind ({n_seeds} seeds per cell)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def motor_figure(motor_results, controllers, n_seeds, path, smooth: bool = False):
    use_style()
    nrows = 3 if smooth else 2
    fig, axes = plt.subplots(nrows, 2, figsize=(11, 3.75 * nrows), sharex="col")
    sweeps = [
        ("motor_tau_ms", MOTOR_TAUS_MS, "motor time constant τ [ms]", "motor_delay_phys"),
        ("motor_delay_phys", MOTOR_DELAYS_PHYS, "motor delay [ms]", "motor_tau_ms"),
    ]
    for col, (key, values, xlabel, other) in enumerate(sweeps):
        xs = np.array(values, dtype=float) * (1000 / 240 if key == "motor_delay_phys" else 1)
        for c in controllers:
            rows = [
                next((r for r in motor_results if r["controller"] == c and r[key] == v and r[other] == 0), None)
                for v in values
            ]
            if any(r is None for r in rows):
                continue
            crash = [100 * r["crash_rate"] for r in rows]
            err = [np.nan if r["ss_err_cm"] is None else r["ss_err_cm"] for r in rows]
            style = dict(color=COLORS.get(c, TEXT2), lw=2, marker="o", ms=4, label=c)
            if c == "PPO robust, no integral":
                style["ls"] = (0, (4, 2))
            axes[0, col].plot(xs, crash, **style)
            axes[1, col].plot(xs, err, **style)
            if smooth:
                sm = [np.nan if r.get("smooth_pct") is None else r["smooth_pct"] for r in rows]
                axes[2, col].plot(xs, sm, **style)
        axes[0, col].set_ylim(-4, 104)
        if smooth:
            never = [
                c
                for c in controllers
                if all(r["crash_rate"] == 0 for r in motor_results if r["controller"] == c and r[other] == 0)
            ]
            if never:
                axes[0, col].text(
                    0.02,
                    0.95,
                    "0% everywhere (lines overlap at 0):\n" + ", ".join(never),
                    transform=axes[0, col].transAxes,
                    fontsize=8,
                    color=TEXT2,
                    va="top",
                )
        axes[0, col].set_ylabel("crash rate [%]")
        axes[1, col].set_yscale("log")
        axes[1, col].set_ylabel("steady-state error [cm, log]\n(non-crashed episodes)")
        axes[-1, col].set_xlabel(xlabel)
        if smooth:
            axes[2, col].set_yscale("log")
            axes[2, col].set_ylabel("smoothness [% hover RPM\nper step, log]")
        axes[0, col].set_title(
            ("First-order motor lag" if col == 0 else "Pure motor delay") + " (nominal mass, no wind)",
            color=TEXT,
            fontsize=11,
            loc="left",
        )
        for ax in axes[:, col]:
            ax.set_xticks(xs, [f"{x:.0f}" for x in xs])
            style_axes(ax)
    for ax in axes[1:].ravel():
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 20, 50, 100]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.suptitle(f"Hover under motor dynamics ({n_seeds} seeds per point)", x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0.05 if nrows == 2 else 0.035, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    global _MODEL_PATH, SMOOTH_MODEL  # read by the SPECS factories (passed to the workers below)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--preset",
        choices=list(PRESETS),
        default="phase1",
        help="controller set and sweeps (see the description above)",
    )
    ap.add_argument("--controllers", nargs="+", default=None, help="subset of the preset's controllers")
    ap.add_argument("--seeds", type=int, default=10, help="seeds per grid cell")
    ap.add_argument("--episode-len", type=float, default=15.0, help="episode length [s]")
    ap.add_argument("--workers", type=int, default=2, help="parallel worker processes")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--nominal-model", default=None, help=f"policy for 'PPO'/'PPO nominal' (default {_MODEL_PATH})")
    ap.add_argument("--smooth-model", default=None, help=f"policy for 'PPO smooth' (default {SMOOTH_MODEL})")
    ap.add_argument("--tag", default="", help="suffix for the output file names (e.g. _s1 for another training seed)")
    ap.add_argument(
        "--from-json", nargs="+", default=None, help="skip the rollouts: re-plot (and merge) earlier results JSON files"
    )
    args = ap.parse_args(argv)
    _MODEL_PATH = args.nominal_model or _MODEL_PATH
    SMOOTH_MODEL = args.smooth_model or SMOOTH_MODEL
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seeds))
    controllers = args.controllers or PRESETS[args.preset]
    if args.preset == "phase3" and "PPO robust, no integral" in controllers and not Path(NOINT_MODEL).exists():
        controllers = [c for c in controllers if c != "PPO robust, no integral"]

    L = args.episode_len
    if args.preset == "phase1":
        jobs = [(c, m, w, 0, seeds, L, 0, 0) for c in controllers for m in MASS_SCALES for w in WIND_ACCELS]
        jobs += [(c, 1.0, 0.0, d, seeds, L, 0, 0) for c in controllers for d in DELAYS if d > 0]
    else:
        jobs = [(c, m, w, 0, seeds, L, 0, 0) for c in controllers for m in MASS_SCALES for w in WIND_ACCELS]
        jobs += [(c, 1.0, 0.0, 0, seeds, L, t, 0) for c in controllers for t in MOTOR_TAUS_MS if t > 0]
        jobs += [(c, 1.0, 0.0, 0, seeds, L, 0, d) for c in controllers for d in MOTOR_DELAYS_PHYS if d > 0]

    stem = {"phase1": "robustness", "phase3": "robustness_phase3", "phase3b": "robustness_phase3b"}[args.preset]
    stem += args.tag
    smooth = args.preset == "phase3b"
    if args.from_json:
        results = [r for f in args.from_json for r in json.loads(Path(f).read_text())]
        (out / f"{stem}.json").write_text(json.dumps(results, indent=1))
    else:
        # Longest jobs (PPO inference) first so the pool stays busy.
        jobs.sort(key=lambda j: not j[0].startswith("PPO"))
        with Pool(args.workers, initializer=_set_model_paths, initargs=(_MODEL_PATH, SMOOTH_MODEL)) as pool:
            results = pool.map(run_cell, jobs, chunksize=1)
        (out / f"{stem}.json").write_text(json.dumps(results, indent=1))
    controllers = [c for c in controllers if any(r["controller"] == c for r in results)]
    sweep = [r for r in results if nominal_motor(r)]
    nom = [r for r in results if r["mass_scale"] == 1.0 and r["wind_accel"] == 0.0]

    if args.preset == "phase1":
        md = markdown(sweep, nom, args.seeds, L, controllers)
    else:
        md = markdown_phase3(sweep, nom, controllers, args.seeds, L, smooth=smooth)
    print(md)
    (out / f"{stem}.md").write_text(md)
    heatmap_figure(sweep, controllers, args.seeds, out / f"{stem}.png", smooth=smooth)
    if args.preset != "phase1":
        motor_figure(nom, controllers, args.seeds, out / f"{stem}_motor.png", smooth=smooth)
    print(f"wrote {out / (stem + '.md')}, {out / (stem + '.png')}")


if __name__ == "__main__":
    main()
