"""Evaluate robust hover policies (checkpoints) on many randomised and nominal episodes.

Used to pick the committed checkpoint instead of trusting EvalCallback's
10-episode ``best_model``. Every model flies the same seeds:

* ``--dr-episodes`` episodes drawn from the full training distribution
  (``ROBUST_TRAIN_CONFIG``: mass, wind + gusts, motor lag / delay, thrust spread,
  sensor noise), seeds 10000, 10001, ...;
* ``--nominal-episodes`` episodes on the nominal system (calm air, instant motors).

Metrics: crashes, steady-state mean error (after 3 s), max tilt, settle time and
action smoothness = mean |delta command| per control step in % of hover RPM.
Ranking: fewest DR crashes first, then the lowest ``err_dr + err_nominal + smoothness``
(cm + cm + % hover RPM per step, i.e. 1 cm of error ~ 1 % RPM per step of chatter).

``--ema ALPHA`` instead flies each policy through a first-order low-pass on its
output, ``u <- u + alpha (a - u)``, to test whether an action filter alone would
smooth an existing policy without breaking it.

    PYTHONPATH=. python scripts/eval_robust.py robust=models/hover_robust_ppo.zip \\
        results/hover_smooth_ft_ppo_*/checkpoints/*.zip --workers 4
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from quadrl.envs import RobustHoverEnv
from quadrl.randomization import ROBUST_TRAIN_CONFIG, RandomizationConfig, randomized
from quadrl.rollout import PPOController, run_episode, tracking_metrics

DR_SEED0 = 10_000


class LowPass:
    """First-order low-pass on a controller's output (evaluation-time action filter)."""

    def __init__(self, inner, alpha: float):
        self.inner, self.alpha, self.name = inner, alpha, f"{inner.name} + EMA {alpha:g}"
        self.u = None

    def reset(self):
        self.inner.reset()
        self.u = None

    def act(self, obs, env):
        a = np.asarray(self.inner.act(obs, env), dtype=float)
        self.u = a if self.u is None else self.u + self.alpha * (a - self.u)
        return self.u


def run_job(job) -> list[dict]:
    label, path, kind, seeds, episode_len, ema = job
    cfg = ROBUST_TRAIN_CONFIG if kind == "dr" else RandomizationConfig()
    env = randomized(RobustHoverEnv)(randomization=cfg, episode_len_sec=episode_len)
    ctrl = PPOController(path, name=label)
    if ema:
        ctrl = LowPass(ctrl, ema)
    out = []
    for s in seeds:
        m = tracking_metrics(run_episode(env, ctrl, seed=s))
        m["smooth_pct"] = m["action_smoothness"] * env.ACTION_SCALE * 100
        out.append({"label": label, "kind": kind, "seed": s, **m})
    env.close()
    return out


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["crashed"]]
    mean = lambda k, f=1.0: float(np.mean([r[k] for r in ok]) * f) if ok else float("nan")
    settle = [r["settle_time_s"] for r in ok if r["settle_time_s"] is not None]
    return {
        "n": len(rows),
        "crashes": len(rows) - len(ok),
        "err_cm": mean("mean_err_m", 100),
        "smooth_pct": mean("smooth_pct"),
        "tilt_deg": mean("max_tilt_deg"),
        "settle_s": float(np.mean(settle)) if settle else float("nan"),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="model zips, optionally as label=path")
    ap.add_argument("--dr-episodes", type=int, default=40, help="randomised episodes per model")
    ap.add_argument("--nominal-episodes", type=int, default=10, help="nominal-dynamics episodes per model")
    ap.add_argument("--episode-len", type=float, default=15.0, help="episode length [s]")
    ap.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    ap.add_argument("--chunk", type=int, default=10, help="episodes per job")
    ap.add_argument("--ema", type=float, default=None, help="fly the policies through a low-pass with this alpha")
    ap.add_argument("--out", type=Path, default=Path("results/eval_robust.json"), help="output JSON")
    args = ap.parse_args(argv)

    models = []
    for m in args.models:
        label, _, path = m.rpartition("=") if "=" in m else (None, None, m)
        p = Path(path)
        label = label or (
            f"{p.parent.parent.name}/{p.stem}" if p.parent.name == "checkpoints" else f"{p.parent.name}/{p.stem}"
        )
        models.append((label, str(p)))
    jobs = []
    for label, path in models:
        for kind, n, s0 in (("dr", args.dr_episodes, DR_SEED0), ("nominal", args.nominal_episodes, 0)):
            seeds = list(range(s0, s0 + n))
            jobs += [
                (label, path, kind, seeds[i : i + args.chunk], args.episode_len, args.ema)
                for i in range(0, n, args.chunk)
            ]
    with Pool(args.workers) as pool:
        rows = [r for chunk in pool.map(run_job, jobs, chunksize=1) for r in chunk]

    table = []
    for label, _ in models:
        dr = summarise([r for r in rows if r["label"] == label and r["kind"] == "dr"])
        nom = summarise([r for r in rows if r["label"] == label and r["kind"] == "nominal"])
        score = dr["err_cm"] + nom["err_cm"] + dr["smooth_pct"]
        table.append({"label": label, "dr": dr, "nominal": nom, "score": score})
    table.sort(key=lambda t: (t["dr"]["crashes"], t["score"]))
    print(
        f"\n{args.dr_episodes} randomised + {args.nominal_episodes} nominal episodes per model, "
        f"{args.episode_len:.0f} s" + (f", EMA alpha {args.ema}" if args.ema else "")
    )
    print(
        "| Model | DR crashes | DR error [cm] | DR smooth [%RPM] | DR tilt [deg] | nominal crashes "
        "| nominal error [cm] | nominal smooth [%RPM] | nominal settle [s] | score |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t in table:
        d, n = t["dr"], t["nominal"]
        print(
            f"| {t['label']} | {d['crashes']}/{d['n']} | {d['err_cm']:.2f} | {d['smooth_pct']:.2f} "
            f"| {d['tilt_deg']:.1f} | {n['crashes']}/{n['n']} | {n['err_cm']:.2f} | {n['smooth_pct']:.2f} "
            f"| {n['settle_s']:.2f} | {t['score']:.2f} |"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"table": table, "episodes": rows}, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
