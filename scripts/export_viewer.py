"""Export trajectories for the 3D web viewer in ``viewer/``.

    python scripts/export_viewer.py results/trajectories
    python scripts/export_viewer.py a.npz b.npz --title "PPO vs PID" --standalone

Writes one ``<name>.json`` per trajectory plus ``index.json`` (the list the viewer
loads) into ``viewer/data/``. Serve the folder and open it in a browser:

    python -m http.server -d viewer 8000      ->  http://localhost:8000

``--standalone`` also writes ``viewer/standalone.html``: one file with three.js, the
viewer and the data inlined. It opens by double-click (no server) and can be shared
or hosted as-is.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from quadrl import viz
from quadrl.rollout import tracking_metrics

VIEWER_DIR = Path(__file__).resolve().parent.parent / "viewer"
FORMAT = "quadrl-trajectory"
VERSION = 1


def _r(a: np.ndarray, nd: int) -> list:
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def trajectory_to_json(traj: dict, max_points: int = 3000) -> dict:
    """Viewer JSON for one trajectory (downsampled to at most ``max_points`` rows)."""
    n = len(traj["t"])
    idx = np.arange(n)
    if n > max_points:
        idx = np.unique(np.linspace(0, n - 1, max_points).round().astype(int))
    meta = traj["meta"]
    try:
        metrics = {
            k: (None if v is None else (bool(v) if isinstance(v, (bool, np.bool_)) else round(float(v), 4)))
            for k, v in tracking_metrics(traj).items()
        }
    except Exception:  # metrics are a nice-to-have; never block the export
        metrics = {}
    out = {
        "format": FORMAT,
        "version": VERSION,
        "label": viz.label(traj),
        "controller": meta.get("controller"),
        "seed": meta.get("seed"),
        "env": meta.get("env"),
        "ctrl_freq": meta.get("ctrl_freq"),
        "crashed": bool(meta.get("crashed", False)),
        "source": meta.get("source"),
        "t": _r(traj["t"][idx], 4),
        "pos": _r(traj["pos"][idx], 4),
        "quat": _r(traj["quat"][idx], 5),
        "target": _r(traj["target"][idx], 4),
        "dist": _r(viz.distance_to_target(traj)[idx], 4),
        "tilt": _r(viz.tilt_deg(traj)[idx], 2),
        "speed": _r(np.linalg.norm(traj["vel"][idx], axis=1), 3),
        "metrics": metrics,
    }
    if meta.get("waypoints"):
        out["waypoints"] = _r(meta["waypoints"], 4)
    if meta.get("gates"):
        out["gates"] = [
            {"pos": _r(g["pos"], 4), "yaw": float(g.get("yaw", 0.0)), "size": float(g.get("size", 0.5))}
            for g in meta["gates"]
        ]
        # Gate passes: the target jumps to the next gate at each pass (the last pass ends the episode).
        tgt = np.asarray(traj["target"])
        jumps = np.flatnonzero(np.any(np.abs(np.diff(tgt, axis=0)) > 1e-6, axis=1)) + 1
        pass_times = [float(traj["t"][i]) for i in jumps]
        if meta.get("finished"):
            pass_times.append(float(traj["t"][-1]))
        out["race"] = {
            "n_gates": len(meta["gates"]),
            "laps": int(meta.get("laps", 1)),
            "track": meta.get("track"),
            "lap_times": [round(float(x), 3) for x in meta.get("lap_times", [])],
            "pass_times": [round(x, 4) for x in pass_times],
            "finished": bool(meta.get("finished")),
        }
    rnd = meta.get("randomization")
    if rnd:  # domain-randomisation perturbation of this episode (wind is drawn as an arrow)
        out["perturbation"] = {
            k: rnd[k] for k in ("mass_scale", "wind_force", "wind_accel", "motor_tau", "motor_delay_phys") if k in rnd
        }
    for k in ("note", "demo"):
        if k in meta:
            out[k] = meta[k]
    return out


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_") or "trajectory"


def write_data_dir(items: list[dict], out_dir: Path, title: str | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    files, used = [], set()
    for it in items:
        stem = _slug(Path(it.get("source") or it["label"]).stem)
        name, k = f"{stem}.json", 2
        while name in used:
            name, k = f"{stem}_{k}.json", k + 1
        used.add(name)
        (out_dir / name).write_text(json.dumps(it, separators=(",", ":")), encoding="utf-8")
        files.append(name)
    manifest = {"format": "quadrl-viewer", "version": VERSION, "title": title, "files": files}
    path = out_dir / "index.json"
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- standalone page
_EXPORT_RE = re.compile(r"export\s*\{([^{}]*)\}\s*;?\s*$")
_IMPORT_LINE = "import * as THREE from './vendor/three.module.min.js';"


def inline_three(bundle_src: str) -> str:
    """Turn the vendored ESM bundle into ``const THREE = (() => {...; return {...}})();``.

    The bundle (built by esbuild, see viewer/vendor/three-entry.js) has no imports and a
    single trailing ``export{a as B,...}``, so this rewrite is exact.
    """
    m = _EXPORT_RE.search(bundle_src.rstrip())
    if not m:
        raise ValueError("unexpected three.js bundle format: no trailing export {...}")
    pairs = []
    for item in m.group(1).split(","):
        item = item.strip()
        if not item:
            continue
        local, _, exported = item.partition(" as ")
        pairs.append(f"{(exported or local).strip()}:{local.strip()}")
    body = bundle_src.rstrip()[: m.start()]
    return "const THREE = (() => {\n" + body + "\nreturn {" + ",".join(pairs) + "};\n})();\n"


def _between(html: str, tag: str, replacement: str) -> str:
    pat = re.compile(rf"<!-- @{tag} -->.*?<!-- /@{tag} -->", re.S)
    if not pat.search(html):
        raise ValueError(f"viewer/index.html is missing the <!-- @{tag} --> marker")
    return pat.sub(lambda _: replacement, html, count=1)


def build_standalone(payload: dict, viewer_dir: Path = VIEWER_DIR) -> str:
    """Single-file HTML page with CSS, three.js, the viewer and ``payload`` inlined."""
    html = (viewer_dir / "index.html").read_text(encoding="utf-8")
    css = (viewer_dir / "style.css").read_text(encoding="utf-8")
    app = (viewer_dir / "app.js").read_text(encoding="utf-8")
    three = (viewer_dir / "vendor" / "three.module.min.js").read_text(encoding="utf-8")
    if _IMPORT_LINE not in app:
        raise ValueError("viewer/app.js must import three via: " + _IMPORT_LINE)
    script = inline_three(three) + app.replace(_IMPORT_LINE, "")
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = _between(html, "style", f"<style>\n{css}</style>")
    html = _between(html, "data", f'<script type="application/json" id="quadrl-data">{data}</script>')
    html = _between(html, "app", '<script type="module">\n' + script.replace("</script", "<\\/script") + "</script>")
    return html


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectories", nargs="+", help=".npz files or directories of them")
    ap.add_argument("--out", default=str(VIEWER_DIR / "data"), help="data directory (default: viewer/data)")
    ap.add_argument("--title", default=None, help="shown in the viewer header")
    ap.add_argument("--max-points", type=int, default=3000, help="downsample longer trajectories")
    ap.add_argument(
        "--standalone",
        nargs="?",
        const=str(VIEWER_DIR / "standalone.html"),
        default=None,
        metavar="PATH",
        help="also write a self-contained HTML file (default: viewer/standalone.html)",
    )
    args = ap.parse_args(argv)

    trajs = viz.load_many(args.trajectories)
    items = [trajectory_to_json(t, args.max_points) for t in trajs]
    manifest = write_data_dir(items, Path(args.out), args.title)
    print(f"wrote {len(items)} trajectories + {manifest}")
    if args.standalone:
        path = Path(args.standalone)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(build_standalone({"title": args.title, "trajectories": items}), encoding="utf-8")
        print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB) - open it directly in a browser")


if __name__ == "__main__":
    main()
