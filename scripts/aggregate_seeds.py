"""Aggregate the multi-seed evaluations into tables and figures (training seeds 0, 1, 2).

Every comparison in the README came from one training seed per configuration. This
script collects the evaluation JSONs of the re-runs (evaluation seeds held fixed),
reports each training seed and the mean ± sample std over seeds, and draws the
seed-spread figures. Inputs (``--raw``, default ``results/seeds``):

* gate racing: ``race_select_{ft,scratch}_s{N}.json`` (``eval_race.py --select --curve``)
  and ``race_eval.json`` (``eval_race.py --models "PPO fine-tune s0=..." ...``);
* smooth robust hover: ``smooth_select_s{N}.json`` (``eval_robust.py``),
  ``robustness_phase3b_s{N}.json`` (``robustness.py --preset phase3b --tag _sN``) and
  ``pid_phase3b_s{N}.json`` (``compare_pid.py --robust-model ... --smooth-model ... --json``);
* nominal hover: ``pid_hover_s{N}.json`` (``compare_pid.py --model ... --json``).

Missing inputs are skipped. The extracted per-seed numbers are written to
``docs/figures/seeds_data.json``; ``--from-data`` redraws the tables and figures
from that file alone, so the results reproduce without the raw evaluation files.

    PYTHONPATH=. python scripts/aggregate_seeds.py
    PYTHONPATH=. python scripts/aggregate_seeds.py --from-data docs/figures/seeds_data.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_race import rank_key  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs/figures"
TRACKS = ("circle", "figure8")
SEEDS = (0, 1, 2)

C_FT, C_SCRATCH, C_PID, C_SMOOTH = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------- statistics
def mean_std(values) -> tuple[float | None, float | None, int]:
    """Mean and sample std (ddof=1) of the non-missing values, and how many there were.

    ``None`` and NaN count as missing. One value gives std 0; none gives (None, None, 0).
    """
    v = np.array([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return None, None, 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def fmt_ms(values, nd: int = 2, scale: float = 1.0, unit: str = "") -> str:
    """``mean ± std`` of the non-missing values, with ``(k/n seeds)`` when some are missing."""
    m, s, k = mean_std([None if x is None else x * scale for x in values])
    if m is None:
        return "–"
    return f"{m:.{nd}f} ± {s:.{nd}f}{unit}" + ("" if k == len(values) else f" ({k}/{len(values)} seeds)")


def fmt(v, nd: int = 2, scale: float = 1.0) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * scale:.{nd}f}"


def band(curves: list[dict[int, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean / min / max over runs at the steps that every run has (curves: {steps: value})."""
    steps = sorted(set.intersection(*(set(c) for c in curves))) if curves else []
    vals = np.array([[c[s] for s in steps] for c in curves], dtype=float).reshape(len(curves), len(steps))
    return np.array(steps), vals.mean(0), vals.min(0), vals.max(0)


# --------------------------------------------------------------------------- extraction
def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _seed_of(path: Path) -> int:
    return int(re.search(r"_s(\d+)", path.stem).group(1))


def extract_race(raw: Path) -> dict | None:
    out: dict = {"curves": {}, "selected": {}, "eval": {}}
    for kind in ("ft", "scratch"):
        for p in sorted(raw.glob(f"race_select_{kind}_s*.json")):
            rows = json.loads(p.read_text())
            s = _seed_of(p)
            out["curves"].setdefault(kind, {})[s] = {r["steps"]: r["finish_rate"] for r in rows}
            best = min(rows, key=rank_key)
            out["selected"].setdefault(kind, {})[s] = {
                "steps": best["steps"],
                "finish_rate": best["finish_rate"],
                "race_time": best["race_time"],
                "gate_frac": best["gate_frac"],
            }
    ev = _load(raw / "race_eval.json") or {}
    for cond, key in (("nominal", "eval"), ("dr", "eval_dr")):
        out[key] = {}
        for track, per in ev.get(cond, {}).get("summary", {}).items():
            for name, s in per.items():
                out[key].setdefault(name, {})[track] = {
                    k: s[k]
                    for k in ("n", "finish_rate", "crash_rate", "race_time", "lap_best", "smooth_pct", "max_speed")
                }
    return out if (out["curves"] or out["eval"]) else None


def _grid_stats(cells: list[dict], controller: str) -> dict | None:
    rows = [r for r in cells if r["controller"] == controller]
    if not rows:
        return None
    nominal_motor = [
        r for r in rows if r["motor_tau_ms"] == 0 and r["motor_delay_phys"] == 0 and r["motor_delay_steps"] == 0
    ]
    motor = [r for r in rows if r["mass_scale"] == 1.0 and r["wind_accel"] == 0.0]
    errs = [r["ss_err_cm"] for r in nominal_motor if r["ss_err_cm"] is not None]
    return {
        "crash_rate": float(np.mean([r["crash_rate"] for r in nominal_motor])),
        "crash_free_cells": int(sum(r["crash_rate"] == 0 for r in nominal_motor)),
        "cells": len(nominal_motor),
        "mean_err_cm": float(np.mean(errs)) if errs else None,
        "worst_cell_cm": float(np.max(errs)) if errs else None,
        "smooth_pct": float(np.mean([r["smooth_pct"] for r in nominal_motor if r.get("smooth_pct") is not None])),
        "motor_crash_rate": float(np.mean([r["crash_rate"] for r in motor])) if motor else None,
        "motor_max_err_cm": max((r["ss_err_cm"] for r in motor if r["ss_err_cm"] is not None), default=None),
    }


def _nominal_stats(eps: list[dict], pct_scale: float) -> dict:
    ok = [m for m in eps if not m["crashed"]]
    settle = [m["settle_time_s"] for m in ok if m["settle_time_s"] is not None]
    return {
        "n": len(eps),
        "crashes": len(eps) - len(ok),
        "settle_s": float(np.mean(settle)) if settle else None,
        "err_cm": float(np.mean([m["mean_err_m"] for m in ok]) * 100) if ok else None,
        "tilt_deg": float(np.mean([m["max_tilt_deg"] for m in ok])) if ok else None,
        # compare_pid stores smoothness in HoverEnv units (1 = 5% hover RPM per step)
        "smooth_pct": float(np.mean([m["action_smoothness"] for m in ok]) * pct_scale) if ok else None,
    }


def _ckpt_name(label: str) -> str:
    """``run/model_2250000_steps`` -> ``2.25M``; ``run/best_model`` -> ``EvalCallback best``."""
    m = re.search(r"model_(\d+)_steps", label)
    if m:
        return f"{int(m.group(1)) / 1e6:.2f}M"
    if label.startswith("models/"):
        return "committed (3.75M)" if label.endswith("hover_smooth_ppo") else label
    return "EvalCallback best" if label.endswith("best_model") else label


def extract_smooth(raw: Path) -> dict | None:
    out: dict = {"select": {}, "grid": {}, "nominal": {}, "ref": {}}
    for p in sorted(raw.glob("smooth_select_s*.json")):
        best = json.loads(p.read_text())["table"][0]
        out["select"][_seed_of(p)] = {
            "label": _ckpt_name(best["label"]),
            "dr_crashes": best["dr"]["crashes"],
            "dr_n": best["dr"]["n"],
            "dr_err_cm": best["dr"]["err_cm"],
            "dr_smooth_pct": best["dr"]["smooth_pct"],
            "nom_err_cm": best["nominal"]["err_cm"],
        }
    for p in sorted(raw.glob("robustness_phase3b_s*.json")):
        cells = json.loads(p.read_text())
        out["grid"][_seed_of(p)] = _grid_stats(cells, "PPO smooth")
        for ref in ("PPO robust", "PID ±25%", "PID full"):
            st = _grid_stats(cells, ref)
            if st:
                out["ref"][ref] = st
    for p in sorted(raw.glob("pid_phase3b_s*.json")):
        m = json.loads(p.read_text())
        label = next(k for k in m if k.startswith("PPO smooth"))
        out["nominal"][_seed_of(p)] = _nominal_stats(m[label], 5.0)
        out["ref"]["PID ±25% nominal"] = _nominal_stats(
            next(v for k, v in m.items() if k.startswith("PID, clipped to ±25%")), 5.0
        )
    return out if any(out[k] for k in ("select", "grid", "nominal")) else None


def extract_hover(raw: Path) -> dict | None:
    out: dict = {"ppo": {}, "ref": {}}
    for p in sorted(raw.glob("pid_hover_s*.json")):
        m = json.loads(p.read_text())
        out["ppo"][_seed_of(p)] = _nominal_stats(m["PPO"], 5.0)
        out["ref"]["PID ±5%"] = _nominal_stats(m["PID"], 5.0)
        out["ref"]["PID full"] = _nominal_stats(m["PID (full authority)"], 5.0)
    return out if out["ppo"] else None


WP_NAMES = {"ft": "Fine-tuned from hover", "scratch": "From scratch"}


def extract_waypoint(raw: Path) -> dict | None:
    ev = _load(raw / "waypoint_eval.json")
    if not ev:
        return None
    out: dict = {}
    for label, s in ev.items():  # labels like "ft_s0", "scratch_s2", "committed_ft"
        out[label] = {
            k: s[k]
            for k in (
                "episodes",
                "waypoints_reached",
                "waypoints_total",
                "reach_rate",
                "completion_rate",
                "mean_completion_time_s",
                "crash_rate",
            )
        }
    return out


def _int_keys(d):
    """JSON turns int keys into strings: undo that for seed and step keys."""
    if isinstance(d, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() else k): _int_keys(v) for k, v in d.items()}
    return d


# --------------------------------------------------------------------------- markdown
RACE_NAMES = {"ft": "PPO fine-tune", "scratch": "PPO from scratch"}


def race_md(race: dict) -> list[str]:
    L = ["## Gate racing: fine-tune from hover vs from scratch", ""]
    if race["selected"]:
        L += [
            "Checkpoint selection (`eval_race.py --select`, 15 nominal episodes per track, seeds 0–14; finish "
            "rate first, then race time, then gates passed):",
            "",
            "| Run | Training seed | Selected checkpoint | Finish rate (selection) | Gates passed (selection) | "
            "Race time (selection) [s] |",
            "|---|---|---|---|---|---|",
        ]
        for kind in ("ft", "scratch"):
            for s, r in sorted(race["selected"].get(kind, {}).items()):
                L.append(
                    f"| {RACE_NAMES[kind]} | {s} | {r['steps'] / 1e6:.2f}M | {r['finish_rate'] * 100:.0f}% | "
                    f"{r['gate_frac'] * 100:.0f}% | {fmt(r['race_time'])} |"
                )
        L.append("")
    ev = race["eval"]
    if ev:
        L += [
            "Final evaluation (`eval_race.py`, 20 nominal episodes per track, seeds 0–19). "
            "Race time = mean over finished races (2 laps); smoothness = mean |Δcommand| per step in % hover RPM.",
            "",
            "| Track | Controller | Finished | Crashed | Race time [s] | Best lap [s] | Smoothness [%] |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in TRACKS:
            for name in ev:
                s = ev[name].get(t)
                if s:
                    L.append(
                        f"| {t} | {name} | {s['finish_rate'] * 100:.0f}% | {s['crash_rate'] * 100:.0f}% | "
                        f"{fmt(s['race_time'])} | {fmt(s['lap_best'])} | {s['smooth_pct']:.2f} |"
                    )
        L += [
            "",
            "**Mean ± std over training seeds** (race time over the seeds that finished at least one race):",
            "",
            "| Track | Controller | Seeds | Finished | Crashed | Race time [s] | Smoothness [%] |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in TRACKS:
            for kind, label in RACE_NAMES.items():
                names = [n for n in ev if n.startswith(label + " s")]
                if not names:
                    continue
                rows = [ev[n][t] for n in names]
                L.append(
                    f"| {t} | {label} | {len(names)} | {fmt_ms([r['finish_rate'] for r in rows], 0, 100, unit='%')} | "
                    f"{fmt_ms([r['crash_rate'] for r in rows], 0, 100, unit='%')} | "
                    f"{fmt_ms([r['race_time'] for r in rows])} | {fmt_ms([r['smooth_pct'] for r in rows])} |"
                )
            if "PID racer" in ev:
                s = ev["PID racer"][t]
                L.append(
                    f"| {t} | PID racer (deterministic) | – | {s['finish_rate'] * 100:.0f}% | "
                    f"{s['crash_rate'] * 100:.0f}% | {fmt(s['race_time'])} | {s['smooth_pct']:.2f} |"
                )
        L.append("")
    dr = race.get("eval_dr")
    if dr:
        n = next(iter(next(iter(dr.values())).values()))["n"]
        L += [
            f"Under the mild perturbation (`eval_race.py --dr`, `RACE_DR`, {n} episodes per track):",
            "",
            "| Track | Controller | Finished | Crashed |",
            "|---|---|---|---|",
        ]
        for t in TRACKS:
            for name in dr:
                L.append(
                    f"| {t} | {name} | {dr[name][t]['finish_rate'] * 100:.0f}% | "
                    f"{dr[name][t]['crash_rate'] * 100:.0f}% |"
                )
            names = [x for x in dr if x.startswith("PPO fine-tune s")]
            if len(names) > 1:
                L.append(
                    f"| {t} | **PPO fine-tune, mean ± std** | "
                    f"{fmt_ms([dr[x][t]['finish_rate'] for x in names], 0, 100, unit='%')} | "
                    f"{fmt_ms([dr[x][t]['crash_rate'] for x in names], 0, 100, unit='%')} |"
                )
        L.append("")
    if race["curves"]:
        L += [
            "Finish rate vs training steps (selection episodes, mean over both tracks; mean [min–max] over seeds):",
            "",
            "| Steps | "
            + " | ".join(f"{RACE_NAMES[k]} ({len(race['curves'][k])} seeds)" for k in race["curves"])
            + " |",
            "|---|" + "---|" * len(race["curves"]),
        ]
        bands = {k: band(list(v.values())) for k, v in race["curves"].items()}
        steps = sorted(set().union(*(set(b[0].tolist()) for b in bands.values())))
        for st in steps:
            cells = []
            for xs, m, lo, hi in bands.values():
                i = np.where(xs == st)[0]
                cells.append(f"{m[i[0]] * 100:.0f}% [{lo[i[0]] * 100:.0f}–{hi[i[0]] * 100:.0f}]" if len(i) else "–")
            L.append(f"| {st / 1e6:.2f}M | " + " | ".join(cells) + " |")
        L.append("")
    return L


def smooth_md(sm: dict) -> list[str]:
    L = ["## Smooth robust hover (`train_robust.py --smooth`)", ""]
    seeds = sorted(set(sm["select"]) | set(sm["grid"]) | set(sm["nominal"]))
    L += [
        "| Training seed | Checkpoint | DR crashes (80) | DR error [cm] | Grid crash rate | Grid mean error [cm] | "
        "Worst cell [cm] | Grid smoothness [%] | Motor sweep crashes | Nominal error [cm] | Nominal settle [s] | "
        "Nominal smoothness [%] |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in seeds:
        se, g, n = sm["select"].get(s, {}), sm["grid"].get(s) or {}, sm["nominal"].get(s) or {}
        L.append(
            f"| {s} | {se.get('label', '–')} | {se.get('dr_crashes', '–')}/{se.get('dr_n', '–')} | "
            f"{fmt(se.get('dr_err_cm'))} | {fmt(g.get('crash_rate'), 1, 100)}% | {fmt(g.get('mean_err_cm'))} | "
            f"{fmt(g.get('worst_cell_cm'))} | {fmt(g.get('smooth_pct'))} | {fmt(g.get('motor_crash_rate'), 0, 100)}% | "
            f"{fmt(n.get('err_cm'))} | {fmt(n.get('settle_s'))} | {fmt(n.get('smooth_pct'))} |"
        )
    col = lambda d, k: [(d.get(s) or {}).get(k) for s in seeds]  # noqa: E731
    L.append(
        f"| **mean ± std** | | {fmt_ms(col(sm['select'], 'dr_crashes'), 1)} | "
        f"{fmt_ms(col(sm['select'], 'dr_err_cm'))} | "
        f"{fmt_ms(col(sm['grid'], 'crash_rate'), 1, 100, unit='%')} | {fmt_ms(col(sm['grid'], 'mean_err_cm'))} | "
        f"{fmt_ms(col(sm['grid'], 'worst_cell_cm'))} | {fmt_ms(col(sm['grid'], 'smooth_pct'))} | "
        f"{fmt_ms(col(sm['grid'], 'motor_crash_rate'), 0, 100, unit='%')} | {fmt_ms(col(sm['nominal'], 'err_cm'))} | "
        f"{fmt_ms(col(sm['nominal'], 'settle_s'))} | {fmt_ms(col(sm['nominal'], 'smooth_pct'))} |"
    )
    L += [
        "",
        "References (do not depend on the smooth policy's training seed):",
        "",
        "| Controller | Grid crash rate | Grid mean error [cm] | Worst cell [cm] | Grid smoothness [%] |",
        "|---|---|---|---|---|",
    ]
    for name in ("PPO robust", "PID ±25%", "PID full"):
        g = sm["ref"].get(name)
        if g:
            L.append(
                f"| {name} | {g['crash_rate'] * 100:.1f}% | {fmt(g['mean_err_cm'])} | {fmt(g['worst_cell_cm'])} | "
                f"{fmt(g['smooth_pct'])} |"
            )
    n = sm["ref"].get("PID ±25% nominal")
    if n:
        L.append(
            f"\nPID ±25% on the nominal hover (20 seeds): error {fmt(n['err_cm'])} cm, settle {fmt(n['settle_s'])} s, "
            f"smoothness {fmt(n['smooth_pct'])}%."
        )
    return L + [""]


def hover_md(h: dict) -> list[str]:
    L = [
        "## Nominal hover: PPO vs PID ±5% (`train_hover.py`, 1M steps, `best_model.zip`)",
        "",
        "`compare_pid.py`, 20 seeds, 15 s. Smoothness = mean |Δcommand| per step in % hover RPM.",
        "",
        "| Controller | Training seed | Crashes | Settle [s] | Steady-state error [cm] | Max tilt [deg] "
        "| Smoothness [%] |",
        "|---|---|---|---|---|---|---|",
    ]
    seeds = sorted(h["ppo"])
    for s in seeds:
        r = h["ppo"][s]
        L.append(
            f"| PPO | {s} | {r['crashes']}/{r['n']} | {fmt(r['settle_s'])} | {fmt(r['err_cm'])} | "
            f"{fmt(r['tilt_deg'], 1)} | {fmt(r['smooth_pct'], 3)} |"
        )
    col = lambda k: [h["ppo"][s][k] for s in seeds]  # noqa: E731
    L.append(
        f"| **PPO mean ± std** | {len(seeds)} seeds | {fmt_ms(col('crashes'), 1)} | {fmt_ms(col('settle_s'))} | "
        f"{fmt_ms(col('err_cm'))} | {fmt_ms(col('tilt_deg'), 1)} | {fmt_ms(col('smooth_pct'), 3)} |"
    )
    for name, r in h["ref"].items():
        L.append(
            f"| {name} | – | {r['crashes']}/{r['n']} | {fmt(r['settle_s'])} | {fmt(r['err_cm'])} | "
            f"{fmt(r['tilt_deg'], 1)} | {fmt(r['smooth_pct'], 3)} |"
        )
    return L + [""]


def waypoint_md(wp: dict) -> list[str]:
    n = next(iter(wp.values()))["episodes"]
    L = [
        "## Waypoints: fine-tune from hover vs from scratch (`train_waypoint.py`, 1M steps, `best_model.zip`)",
        "",
        f"`eval_waypoint.py --seeds {n}` ({n} courses, same courses for every policy). All six runs use one "
        "reconstructed recipe (fine-tune: `--init-from models/hover_ppo.zip --lr 3e-4 --reset-critic "
        "--init-log-std -1.6`; scratch: defaults; `--torch-threads 1`). The original commands were not recorded and "
        "the seed-0 re-runs do not reproduce the committed models (last two rows), so compare the re-runs with each "
        "other, not with the committed models.",
        "",
        "| Policy | Training seed | Waypoints reached | Courses completed | Time to finish [s] | Crash rate |",
        "|---|---|---|---|---|---|",
    ]
    for kind, name in WP_NAMES.items():
        labels = sorted(k for k in wp if k.startswith(kind + "_s"))
        for k in labels:
            r = wp[k]
            L.append(
                f"| {name} | {k.split('_s')[-1]} | {r['reach_rate'] * 100:.1f}% | {r['completion_rate'] * 100:.0f}% | "
                f"{fmt(r['mean_completion_time_s'], 1)} | {r['crash_rate'] * 100:.0f}% |"
            )
        if len(labels) > 1:
            col = lambda key, labels=labels: [wp[k][key] for k in labels]  # noqa: E731
            L.append(
                f"| **{name}, mean ± std** | {len(labels)} seeds | {fmt_ms(col('reach_rate'), 1, 100, unit='%')} | "
                f"{fmt_ms(col('completion_rate'), 0, 100, unit='%')} | {fmt_ms(col('mean_completion_time_s'), 1)} | "
                f"{fmt_ms(col('crash_rate'), 0, 100, unit='%')} |"
            )
    for k in sorted(k for k in wp if k.startswith("committed")):
        r = wp[k]
        L.append(
            f"| committed model ({k.removeprefix('committed_')}) | 0 | {r['reach_rate'] * 100:.1f}% | "
            f"{r['completion_rate'] * 100:.0f}% | {fmt(r['mean_completion_time_s'], 1)} | "
            f"{r['crash_rate'] * 100:.0f}% |"
        )
    return L + [""]


# --------------------------------------------------------------------------- figures
def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def fig_race_curve(race: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for kind, color in (("ft", C_FT), ("scratch", C_SCRATCH)):
        curves = race["curves"].get(kind)
        if not curves:
            continue
        xs, m, lo, hi = band(list(curves.values()))
        ax.fill_between(xs / 1e6, lo * 100, hi * 100, color=color, alpha=0.18, lw=0)
        ax.plot(
            xs / 1e6,
            m * 100,
            color=color,
            lw=2.2,
            marker="o",
            ms=4,
            label=f"{RACE_NAMES[kind]} (mean, min–max of {len(curves)} seeds)",
        )
    ax.set_ylim(-3, 103)
    ax.set_xlabel("training steps [M]")
    ax.set_ylabel("races finished [%]")
    ax.set_title(
        "Gate racing: finish rate vs training steps (15 races per track per checkpoint)",
        color=TEXT,
        fontsize=10.5,
        loc="left",
    )
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def fig_race_times(race: dict, path: Path) -> None:
    ev = race["eval"]
    groups = [("PPO fine-tune", C_FT), ("PPO from scratch", C_SCRATCH), ("PID racer", C_PID)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    rng = np.random.default_rng(1)
    for col, t in enumerate(TRACKS):
        for x, (label, color) in enumerate(groups):
            names = [n for n in ev if n == label or n.startswith(label + " s")]
            fin = [ev[n][t]["finish_rate"] * 100 for n in names]
            rt = [ev[n][t]["race_time"] for n in names]
            jit = rng.uniform(-0.12, 0.12, len(names)) if len(names) > 1 else np.zeros(len(names))
            for row, vals in ((0, fin), (1, rt)):
                ax = axes[row, col]
                pts = [(x + j, v) for j, v in zip(jit, vals) if v is not None]
                if pts:
                    ax.scatter(*zip(*pts), s=42, color=color, edgecolor="white", linewidth=0.8, zorder=3)
                    mv = float(np.mean([v for _, v in pts]))
                    ax.hlines(mv, x - 0.28, x + 0.28, color=color, lw=2.4, zorder=2)
                    ax.text(
                        x + 0.32, mv, f"{mv:.0f}%" if row == 0 else f"{mv:.1f} s", color=TEXT2, fontsize=8, va="center"
                    )
                missing = sum(v is None for v in vals)
                if row == 1 and missing:
                    ax.text(
                        x,
                        0.04,
                        f"{missing}/{len(vals)} seeds\nfinish no race",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=TEXT2,
                    )
        axes[0, col].set_ylim(-5, 108)
        axes[0, col].set_title(f"{t}: races finished (20 per seed)", color=TEXT, fontsize=10.5, loc="left")
        axes[1, col].set_title(f"{t}: 2-lap race time (finished races)", color=TEXT, fontsize=10.5, loc="left")
        top = max([ev[n][t]["race_time"] for n in ev if ev[n][t]["race_time"] is not None], default=10)
        axes[1, col].set_ylim(0, top * 1.12)
        axes[0, col].set_ylabel("finished [%]")
        axes[1, col].set_ylabel("race time [s]")
        for ax in axes[:, col]:
            style_axes(ax)
            ax.set_xlim(-0.5, len(groups) - 0.3)
        axes[1, col].set_xticks(range(len(groups)), [g[0] for g in groups])
    fig.suptitle(
        "Gate racing over training seeds: dots = one training seed, line = mean (PID: deterministic)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def fig_hover(sm: dict | None, h: dict | None, path: Path) -> None:
    """2 x 2: nominal hover (Phase 1) and the smooth robust policy on the mass x wind grid; error and smoothness."""
    C_REF = "#999999"
    panels = []
    if h:
        ppo = [h["ppo"][s] for s in sorted(h["ppo"])]
        pid = h["ref"]["PID ±5%"]
        panels += [
            (
                "Nominal hover: steady-state error [cm]",
                [("PPO nominal", C_FT, [r["err_cm"] for r in ppo]), ("PID ±5%", C_PID, [pid["err_cm"]])],
                False,
            ),
            (
                "Nominal hover: |Δcmd| [% hover RPM/step, log]",
                [("PPO nominal", C_FT, [r["smooth_pct"] for r in ppo]), ("PID ±5%", C_PID, [pid["smooth_pct"]])],
                True,
            ),
        ]
    if sm and sm["grid"]:
        grid = [g for _, g in sorted(sm["grid"].items()) if g]
        ref = lambda name, key: [sm["ref"][name][key]] if name in sm["ref"] else []  # noqa: E731
        for key, title, log in (
            ("mean_err_cm", "Mass × wind grid: mean error [cm]", False),
            ("smooth_pct", "Mass × wind grid: |Δcmd| [% hover RPM/step, log]", True),
        ):
            panels.append(
                (
                    title,
                    [
                        ("PPO smooth", C_SMOOTH, [g[key] for g in grid]),
                        ("PPO robust\n(seed 0 only)", C_REF, ref("PPO robust", key)),
                        ("PID ±25%", C_PID, ref("PID ±25%", key)),
                    ],
                    log,
                )
            )
    if not panels:
        return
    ncols = 2
    nrows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.9 * nrows), squeeze=False)
    rng = np.random.default_rng(2)
    for ax, (title, groups, log) in zip(axes.ravel(), panels):
        for x, (label, color, vals) in enumerate(groups):
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            jit = rng.uniform(-0.1, 0.1, len(vals)) if len(vals) > 1 else np.zeros(1)
            ax.scatter(x + jit, vals, s=42, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            mv = float(np.mean(vals))
            ax.hlines(mv, x - 0.25, x + 0.25, color=color, lw=2.4, zorder=2)
            ax.annotate(f"{mv:.2f}" if mv < 10 else f"{mv:.1f}", (x + 0.28, mv), color=TEXT2, fontsize=8, va="center")
        ax.set_xticks(range(len(groups)), [g[0] for g in groups])
        ax.set_xlim(-0.5, len(groups) - 0.2)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            ax.set_ylim(bottom=0)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        style_axes(ax)
    for ax in axes.ravel()[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Hover over training seeds: dots = one training seed, line = mean (PID: deterministic)",
        x=0.01,
        ha="left",
        color=TEXT,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "results/seeds")
    ap.add_argument("--from-data", type=Path, default=None, help="redraw from a seeds_data.json instead")
    ap.add_argument("--out", type=Path, default=FIG)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.from_data:
        data = _int_keys(json.loads(args.from_data.read_text()))
    else:
        data = {
            "race": extract_race(args.raw),
            "smooth": extract_smooth(args.raw),
            "hover": extract_hover(args.raw),
            "waypoint": extract_waypoint(args.raw),
        }
        (args.out / "seeds_data.json").write_text(json.dumps(data, indent=1))
        data = _int_keys(json.loads((args.out / "seeds_data.json").read_text()))

    md = [
        "# Multi-seed results",
        "",
        "Generated by `scripts/aggregate_seeds.py`. Each configuration was trained with 3 training seeds (0, 1, 2) "
        "unless stated; evaluation seeds are the same for every policy. ± is the sample std over training seeds "
        "(n = 3, so treat it as a rough spread, not a confidence interval).",
        "",
    ]
    if data["race"]:
        md += race_md(data["race"])
        if data["race"]["curves"]:
            fig_race_curve(data["race"], args.out / "race_learning_curve_seeds.png")
        if data["race"]["eval"]:
            fig_race_times(data["race"], args.out / "race_times_seeds.png")
    if data["smooth"]:
        md += smooth_md(data["smooth"])
    if data["hover"]:
        md += hover_md(data["hover"])
    if data.get("waypoint"):
        md += waypoint_md(data["waypoint"])
    if data["smooth"] or data["hover"]:
        fig_hover(data["smooth"], data["hover"], args.out / "hover_seeds_summary.png")
    (args.out / "seeds_summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
