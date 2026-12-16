"""Learning curves of the Phase 3 robust hover runs (EvalCallback on the randomised env).

    PYTHONPATH=. python scripts/plot_robust_training.py \
        --run "PPO robust=results/hover_robust_ppo_<stamp>" \
        --run "PPO robust, no integral=results/hover_robust_noint_ppo_<stamp>" \
        --out docs/figures/robust_training_curve.png

Left: mean eval return (10 randomised episodes per point, full training distribution).
Right: share of eval episodes that ran to the time limit without crashing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"PPO robust": "#f47230", "PPO robust, no integral": "#999999"}


def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="LABEL=RUN_DIR (has evaluations.npz)")
    ap.add_argument("--out", type=Path, default=Path("docs/figures/robust_training_curve.png"))
    ap.add_argument("--smooth", type=int, default=5, help="moving-average window (eval points)")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig, (ax_r, ax_s) = plt.subplots(1, 2, figsize=(11, 4.2))
    for spec in args.run:
        label, run = spec.split("=", 1)
        d = np.load(Path(run) / "evaluations.npz")
        t = d["timesteps"] / 1e6
        ret = d["results"].mean(axis=1)
        full = d["ep_lengths"].max()  # time-limit length
        survive = 100 * (d["ep_lengths"] >= full).mean(axis=1)
        k = max(1, args.smooth)
        sm = lambda y, k=k: np.convolve(np.pad(y, (k - 1, 0), mode="edge"), np.ones(k) / k, mode="valid")
        c = COLORS.get(label, TEXT2)
        ax_r.plot(t, ret, color=c, lw=1, alpha=0.3)
        ax_r.plot(t, sm(ret), color=c, lw=2, label=label)
        ax_s.plot(t, sm(survive), color=c, lw=2, label=label)
        best = int(np.argmax(ret))
        print(
            f"{label}: best eval return {ret[best]:.1f} at {t[best]:.2f}M steps; "
            f"last 10 evals: return {ret[-10:].mean():.1f}, survival {survive[-10:].mean():.0f}%"
        )
    ax_r.set_ylabel("mean eval return")
    ax_r.set_title("Eval return, randomised env (10 episodes per point)", color=TEXT, fontsize=11, loc="left")
    ax_s.set_ylabel("episodes without a crash [%]")
    ax_s.set_ylim(-3, 103)
    ax_s.set_title("Survival rate (moving average)", color=TEXT, fontsize=11, loc="left")
    for ax in (ax_r, ax_s):
        ax.set_xlabel("training steps [millions]")
        ax.set_xlim(left=0)
        style_axes(ax)
    if len(args.run) >= 2:
        ax_s.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
