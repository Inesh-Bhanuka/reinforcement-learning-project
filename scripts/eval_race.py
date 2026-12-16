"""Evaluate gate racers: PPO racer, PID racer, hover policy zero-shot (Phase 2).

    python scripts/eval_race.py                                   # default controllers, 20 episodes / track
    python scripts/eval_race.py --episodes 20 --dr                # under the mild RACE_DR perturbation
    python scripts/eval_race.py --select results/race_ft_*/checkpoints/*.zip --curve results/race_curve_ft.json

Each controller flies ``--episodes`` episodes on every track in ``--tracks``
(seeds ``--seed0 ..``; the seed sets the start-pad jitter and, with ``--jitter``,
the gate jitter and, with ``--dr``, the perturbation). Metrics per controller and
track: lap completion rate (all laps finished), crash rate, gates passed / total,
mean and best lap time (completed laps; lap 1 includes the take-off), mean total
race time of finished runs, max and mean speed, and smoothness (mean |delta
command| per control step in % of hover RPM).

Without ``--select`` it saves the seed-``seed0`` trajectory of each controller and
track to ``results/trajectories/race_<controller>_<track>.npz``, writes
``results/race_eval.json`` and the markdown table ``docs/figures/race_results.md``.

With ``--select`` it ranks checkpoints (finish rate first, then mean race time,
then gates passed) and, with ``--curve``, stores (steps, finish rate, return,
race time) per checkpoint for the learning-curve figure. ``--models`` adds more
PPO racers (e.g. other training seeds) to a normal evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quadrl.baselines.race_pid import PID_BEST, RacePIDController
from quadrl.envs import GateRaceEnv
from quadrl.randomization import RACE_DR, randomized
from quadrl.rollout import PPOController, run_episode, save_trajectory

ROOT = Path(__file__).resolve().parent.parent


class HoverZeroShot(PPOController):
    """The hover policy flying the race env: it sees the first 111 entries (next gate centre as target)."""

    def act(self, obs, env):
        action, _ = self.model.predict(obs[..., :111], deterministic=True)
        return action


def make_controller(spec: dict):
    kind = spec["kind"]
    if kind == "ppo":
        return PPOController(spec["path"], name=spec["name"])
    if kind == "hover":
        return HoverZeroShot(spec["path"], name=spec["name"])
    if kind == "pid":
        return RacePIDController(**spec.get("params", PID_BEST), name=spec["name"])
    raise ValueError(kind)


def _env(track, laps, jitter, dr):
    kw = dict(track=track, laps=laps)
    if jitter:
        kw.update(gate_jitter_pos=0.15, gate_jitter_yaw=0.25)
    if dr:
        return randomized(GateRaceEnv)(randomization=RACE_DR, **kw)
    return GateRaceEnv(**kw)


def episode_metrics(tr: dict, action_scale: float) -> dict:
    m = tr["meta"]
    speed = np.linalg.norm(tr["vel"], axis=1)
    da = np.abs(np.diff(tr["action"], axis=0)).mean() if len(tr["action"]) > 1 else 0.0
    return {
        "finished": bool(m["finished"]),
        "crashed": bool(m["crashed"]),
        "frame_hit": bool(m.get("frame_hit")),
        "gates_passed": int(m["gates_passed"]),
        "gates_total": int(m["gates_total"]),
        "lap_times": [float(x) for x in m["lap_times"]],
        "time": float(tr["t"][-1]),
        "race_time": float(sum(m["lap_times"])) if m["finished"] else None,
        "return": float(tr["reward"].sum()),
        "max_speed": float(speed.max()),
        "mean_speed": float(speed.mean()),
        "smooth_pct": float(da * action_scale * 100),
        "max_tilt_deg": float(np.degrees(np.abs(tr["rpy"][:, :2]).max())),
    }


def run_job(job):
    spec, track, seeds, laps, jitter, dr, save_dir = job
    env = _env(track, laps, jitter, dr)
    ctrl = make_controller(spec)
    out = []
    for s in seeds:
        tr = run_episode(env, ctrl, seed=s)
        out.append(episode_metrics(tr, env.ACTION_SCALE))
        if save_dir and s == seeds[0]:
            slug = re.sub(r"[^a-z0-9]+", "_", spec["name"].lower()).strip("_")
            suffix = ("_dr" if dr else "") + ("_jitter" if jitter else "")
            save_trajectory(tr, Path(save_dir) / f"race_{slug}_{track}{suffix}.npz")
    env.close()
    return spec["name"], track, out


def summarise(eps: list[dict]) -> dict:
    n = len(eps)
    laps = [t for e in eps for t in e["lap_times"]]
    race = [e["race_time"] for e in eps if e["race_time"] is not None]
    mean = lambda k: float(np.mean([e[k] for e in eps]))
    return {
        "n": n,
        "finish_rate": sum(e["finished"] for e in eps) / n,
        "crash_rate": sum(e["crashed"] for e in eps) / n,
        "gates_passed": int(sum(e["gates_passed"] for e in eps)),
        "gates_total": int(sum(e["gates_total"] for e in eps)),
        "lap_mean": float(np.mean(laps)) if laps else None,
        "lap_best": float(np.min(laps)) if laps else None,
        "lap2_mean": float(np.mean([e["lap_times"][1] for e in eps if len(e["lap_times"]) > 1]))
        if any(len(e["lap_times"]) > 1 for e in eps)
        else None,
        "race_time": float(np.mean(race)) if race else None,
        "return": mean("return"),
        "max_speed": float(np.max([e["max_speed"] for e in eps])),
        "mean_speed": mean("mean_speed"),
        "smooth_pct": mean("smooth_pct"),
        "max_tilt_deg": mean("max_tilt_deg"),
    }


def fmt(v, nd=2):
    return "–" if v is None else f"{v:.{nd}f}"


def markdown(results: dict, title: str) -> str:
    lines = [
        f"## {title}",
        "",
        "| Track | Controller | Laps completed | Crashes | Gates passed | Race time [s] | Mean lap [s] | "
        "Best lap [s] | Lap 2 [s] | Max speed [m/s] | Mean speed [m/s] | Smoothness [% RPM] | Max tilt [deg] |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for track, per in results.items():
        for name, s in per.items():
            lines.append(
                f"| {track} | {name} | {s['finish_rate'] * 100:.0f}% | {s['crash_rate'] * 100:.0f}% | "
                f"{s['gates_passed']}/{s['gates_total']} | {fmt(s['race_time'])} | {fmt(s['lap_mean'])} | "
                f"{fmt(s['lap_best'])} | {fmt(s['lap2_mean'])} | {s['max_speed']:.2f} | {s['mean_speed']:.2f} | "
                f"{s['smooth_pct']:.2f} | {s['max_tilt_deg']:.0f} |"
            )
    return "\n".join(lines) + "\n"


def evaluate(specs, tracks, seeds, laps, jitter, dr, workers, save_dir=None):
    jobs = [(spec, t, seeds, laps, jitter, dr, save_dir) for spec in specs for t in tracks]
    if workers > 1:
        with Pool(workers) as pool:
            outs = pool.map(run_job, jobs)
    else:
        outs = [run_job(j) for j in jobs]
    res: dict = {t: {} for t in tracks}
    raw: dict = {t: {} for t in tracks}
    for name, t, eps in outs:
        res[t][name] = summarise(eps)
        raw[t][name] = eps
    return res, raw


def rank_key(row: dict) -> tuple:
    """Checkpoint ranking: finish rate, then mean race time, then (no finishes anywhere) gates passed."""
    return -row["finish_rate"], row["race_time"] if row["race_time"] else 1e9, -row.get("gate_frac", 0.0)


def step_of(path: str) -> int:
    m = re.search(r"model_(\d+)_steps", path)
    return int(m.group(1)) if m else -1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ppo", default=str(ROOT / "models/race_ppo.zip"), help="PPO racer to evaluate")
    ap.add_argument("--ppo-scratch", default=None, help="also evaluate the from-scratch racer")
    ap.add_argument("--hover", default=str(ROOT / "models/hover_smooth_ppo.zip"), help="'' to skip zero-shot")
    ap.add_argument(
        "--models",
        nargs="+",
        default=[],
        metavar="LABEL=PATH",
        help="more PPO racers to evaluate (e.g. other training seeds)",
    )
    ap.add_argument("--no-pid", action="store_true", help="skip the PID racer")
    ap.add_argument("--tracks", nargs="+", default=["circle", "figure8"], help="tracks to race on (circle, figure8)")
    ap.add_argument("--laps", type=int, default=2, help="laps per race")
    ap.add_argument("--episodes", type=int, default=20, help="races per controller and track")
    ap.add_argument("--seed0", type=int, default=0, help="first episode seed")
    ap.add_argument("--jitter", action="store_true", help="gate jitter as at the end of training")
    ap.add_argument("--dr", action="store_true", help="mild perturbation (RACE_DR)")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--select", nargs="+", default=None, help="rank these checkpoints instead")
    ap.add_argument("--curve", default=None, help="with --select: write per-checkpoint results to this JSON")
    ap.add_argument(
        "--out-json", default=str(ROOT / "results/race_eval.json"), help="where to write the full results (JSON)"
    )
    ap.add_argument(
        "--out-md", default=str(ROOT / "docs/figures/race_results.md"), help="where to write the markdown table"
    )
    ap.add_argument("--no-save", action="store_true", help="do not save trajectories")
    args = ap.parse_args(argv)
    seeds = list(range(args.seed0, args.seed0 + args.episodes))

    if args.select:
        paths = sorted(args.select, key=step_of)
        specs = [{"kind": "ppo", "path": p, "name": p} for p in paths]
        res, _ = evaluate(specs, args.tracks, seeds, args.laps, args.jitter, args.dr, args.workers)
        rows = []
        for p in paths:
            per = [res[t][p] for t in args.tracks]
            fin = float(np.mean([s["finish_rate"] for s in per]))
            rt = [s["race_time"] for s in per]
            rows.append(
                {
                    "path": p,
                    "steps": step_of(p),
                    "finish_rate": fin,
                    "crash_rate": float(np.mean([s["crash_rate"] for s in per])),
                    "return": float(np.mean([s["return"] for s in per])),
                    "race_time": float(np.mean(rt)) if all(r is not None for r in rt) else None,
                    "gate_frac": float(np.mean([s["gates_passed"] / s["gates_total"] for s in per])),
                    "smooth_pct": float(np.mean([s["smooth_pct"] for s in per])),
                    "per_track": {t: res[t][p] for t in args.tracks},
                }
            )
            r = rows[-1]
            print(
                f"{p}: finish {fin:.2f} crash {r['crash_rate']:.2f} gates {r['gate_frac']:.2f} "
                f"race {fmt(r['race_time'])} s return {r['return']:.1f} smooth {r['smooth_pct']:.2f}",
                flush=True,
            )
        best = sorted(rows, key=rank_key)[0]
        print(f"\nbest: {best['path']}")
        if args.curve:
            Path(args.curve).parent.mkdir(parents=True, exist_ok=True)
            Path(args.curve).write_text(json.dumps(rows, indent=1))
        return

    specs = []
    if args.ppo:
        specs.append({"kind": "ppo", "path": args.ppo, "name": "PPO racer"})
    if args.ppo_scratch:
        specs.append({"kind": "ppo", "path": args.ppo_scratch, "name": "PPO from scratch"})
    for m in args.models:
        label, _, path = m.partition("=")
        specs.append({"kind": "ppo", "path": path, "name": label})
    if not args.no_pid:
        specs.append({"kind": "pid", "name": "PID racer", "params": PID_BEST})
    if args.hover:
        specs.append({"kind": "hover", "path": args.hover, "name": "Hover zero-shot"})
    save_dir = None if args.no_save else ROOT / "results/trajectories"
    res, raw = evaluate(specs, args.tracks, seeds, args.laps, args.jitter, args.dr, args.workers, save_dir)
    cond = ("mild perturbation (RACE_DR)" if args.dr else "nominal dynamics") + (", gate jitter" if args.jitter else "")
    title = f"Gate racing, {args.laps} laps, {args.episodes} episodes per track, {cond}"
    md = markdown(res, title)
    print(md)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    key = ("dr" if args.dr else "nominal") + ("_jitter" if args.jitter else "")
    prev[key] = {"title": title, "summary": res, "episodes": raw, "pid_params": PID_BEST}
    out.write_text(json.dumps(prev, indent=1))
    mdp = Path(args.out_md)
    mdp.parent.mkdir(parents=True, exist_ok=True)
    sections = {k: markdown(v["summary"], v["title"]) for k, v in prev.items()}
    order = [k for k in ("nominal", "nominal_jitter", "dr", "dr_jitter") if k in sections]
    mdp.write_text(
        "# Gate racing results\n\nGenerated by `scripts/eval_race.py`. Race time = both laps, finished "
        "runs only; lap 1 includes the take-off from the start pad. Smoothness = mean |Δcommand| per "
        "control step in % of hover RPM.\n\n" + "\n".join(sections[k] for k in order)
    )
    print(f"wrote {out} and {mdp}")


if __name__ == "__main__":
    main()
