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

    PYTHONPATH=. python scripts/robustness.py --seeds 10 --workers 2

Outputs: results/robustness.md, results/robustness.png, results/robustness.json.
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
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from quadrl.baselines import FullAuthorityHoverEnv, PIDController
from quadrl.envs import HoverEnv
from quadrl.randomization import RandomizationConfig, randomized
from quadrl.rollout import PPOController, run_episode, tracking_metrics

MASS_SCALES = [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
WIND_ACCELS = [0.0, 0.5, 1.0, 1.5]  # m/s^2; force = accel * 0.027 kg
DELAYS = [0, 1, 2, 3]
CONTROLLERS = ["PPO", "PID", "PID (full authority)"]

TEXT, TEXT2 = "#191919", "#666666"
# Sequential single-hue blue ramp (light -> dark).
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

_MODEL_PATH = "models/hover_ppo.zip"


def make(controller: str, cfg: RandomizationConfig, episode_len: float):
    if controller == "PID (full authority)":
        return randomized(FullAuthorityHoverEnv)(randomization=cfg, episode_len_sec=episode_len), PIDController(clip=False)
    env = randomized(HoverEnv)(randomization=cfg, episode_len_sec=episode_len)
    return env, (PPOController(_MODEL_PATH) if controller == "PPO" else PIDController(clip=True))


def run_cell(job) -> dict:
    controller, mass, wind, delay, seeds, episode_len = job
    cfg = RandomizationConfig(mass_scale=(mass, mass), wind_accel=(wind, wind), motor_delay_steps=(delay, delay))
    env, ctrl = make(controller, cfg, episode_len)
    ms = [tracking_metrics(run_episode(env, ctrl, seed=s)) for s in seeds]
    env.close()
    ok = [m["mean_err_m"] for m in ms if not m["crashed"]]
    return {
        "controller": controller, "mass_scale": mass, "wind_accel": wind, "motor_delay_steps": delay,
        "n": len(ms), "crash_rate": float(np.mean([m["crashed"] for m in ms])),
        "ss_err_cm": float(np.mean(ok) * 100) if ok else None,
        "ss_err_cm_std": float(np.std(ok) * 100) if ok else None,
    }


def grid(results, controller, key):
    g = np.full((len(MASS_SCALES), len(WIND_ACCELS)), np.nan)
    for r in results:
        if r["controller"] == controller and r["motor_delay_steps"] == 0:
            v = r[key]
            g[MASS_SCALES.index(r["mass_scale"]), WIND_ACCELS.index(r["wind_accel"])] = np.nan if v is None else v
    return g


def markdown(results, delay_results, n_seeds, episode_len) -> str:
    out = [
        f"Robustness of hover control to model mismatch: {n_seeds} seeds per cell, {episode_len:.0f} s episodes. "
        "Wind is a constant horizontal force (0.5 m/s² ≙ 0.0135 N on the 27 g Crazyflie) in a random "
        "direction per seed; the controllers are not told the true mass.",
        "",
    ]
    for key, title, f in [
        ("crash_rate", "Crash rate", lambda v: "–" if np.isnan(v) else f"{100 * v:.0f}%"),
        ("ss_err_cm", "Steady-state mean error [cm] (episodes that did not crash; – = all crashed)",
         lambda v: "–" if np.isnan(v) else f"{v:.1f}"),
    ]:
        out += [f"### {title}", ""]
        for c in CONTROLLERS:
            g = grid(results, c, key)
            out += [f"**{c}**", "", "| mass \\ wind [m/s²] | " + " | ".join(f"{w:g}" for w in WIND_ACCELS) + " |",
                    "|---" * (len(WIND_ACCELS) + 1) + "|"]
            out += [f"| {m:g}× | " + " | ".join(f(v) for v in g[i]) + " |" for i, m in enumerate(MASS_SCALES)]
            out.append("")
    out += ["### Motor delay (nominal mass, no wind)", "",
            "| Controller | " + " | ".join(f"{d} step{'s' if d != 1 else ''} ({d * 33} ms)" for d in DELAYS) + " |",
            "|---" * (len(DELAYS) + 1) + "|"]
    for c in CONTROLLERS:
        cells = []
        for d in DELAYS:
            r = next(r for r in delay_results if r["controller"] == c and r["motor_delay_steps"] == d)
            err = "–" if r["ss_err_cm"] is None else f"{r['ss_err_cm']:.1f} cm"
            cells.append(f"{100 * r['crash_rate']:.0f}% crash, {err}")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    out += ["", "Thrust headroom: the RL action space (and the clipped PID) can only command ±5% RPM, i.e. "
            "0.90–1.10× hover thrust, so with ±10% mass there is almost no margin left and at 0.8× / 1.2× "
            "the drone physically cannot hold altitude (it climbs out of the arena or sinks to the ground)."]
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episode-len", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seeds))

    jobs = [(c, m, w, 0, seeds, args.episode_len) for c in CONTROLLERS for m in MASS_SCALES for w in WIND_ACCELS]
    jobs += [(c, 1.0, 0.0, d, seeds, args.episode_len) for c in CONTROLLERS for d in DELAYS if d > 0]
    with Pool(args.workers) as pool:
        results = pool.map(run_cell, jobs)
    sweep = [r for r in results if r["motor_delay_steps"] == 0]
    delay_results = [r for r in results if r["mass_scale"] == 1.0 and r["wind_accel"] == 0.0]
    (out / "robustness.json").write_text(json.dumps(results, indent=1))

    md = markdown(sweep, delay_results, args.seeds, args.episode_len)
    print(md)
    (out / "robustness.md").write_text(md)

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig, axes = plt.subplots(2, len(CONTROLLERS), figsize=(12, 9), sharex=True, sharey=True)
    err_max = np.nanmax([grid(sweep, c, "ss_err_cm") for c in CONTROLLERS])
    for k, c in enumerate(CONTROLLERS):
        heatmap(axes[0, k], 100 * grid(sweep, c, "crash_rate"), 100, lambda v: f"{v:.0f}%", f"{c}: crash rate")
        heatmap(axes[1, k], grid(sweep, c, "ss_err_cm"), err_max, lambda v: f"{v:.1f}",
                f"{c}: steady-state error [cm]")
    for ax in axes[1]:
        ax.set_xlabel("wind [m/s²]  (×0.027 kg = N)", color=TEXT, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("mass scale", color=TEXT, fontsize=9)
    fig.suptitle(f"Hover under mass mismatch and constant wind ({args.seeds} seeds per cell)",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=150, facecolor="white")
    print(f"wrote {out / 'robustness.md'}, {out / 'robustness.png'}")


if __name__ == "__main__":
    main()
