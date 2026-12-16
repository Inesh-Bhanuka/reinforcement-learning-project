# Watching the drone fly

Four tools, all working from the same saved trajectories (`.npz`, format in
`quadrl/rollout.py`):

| Tool | What you get |
|---|---|
| `scripts/record.py` | Rolls out controllers (PPO, PID) and saves trajectories |
| `scripts/replay.py` | Plays trajectories back in the PyBullet window |
| `scripts/render_video.py` | Renders a GIF / MP4 without a display (for the README, slides) |
| `scripts/export_viewer.py` + `viewer/` | Interactive 3D web viewer, also as a single shareable HTML file |

All commands run from the repository root with the virtualenv active (and the project
installed with `pip install -e .`). They are the same on Windows (PowerShell / cmd)
and Linux/macOS. On Windows, use `\` in paths if you like; `/` works too.

## 1. Record trajectories

```bash
python scripts/record.py --model models/hover_ppo.zip --seeds 0-4
python scripts/record.py --model models/hover_ppo.zip --pid --seeds 0 1 2
python scripts/record.py --model "PPO v2=results/run2/best_model.zip" --seeds 0
python scripts/record.py --pid --env waypoint --episode-len 20
```

Files go to `results/trajectories/<env>_<controller>_seed<N>.npz` (change with `--out`).
`--model` can be repeated; `NAME=PATH` sets the label shown in legends. `--env race` flies
`GateRaceEnv` (`--track circle|figure8`, `--laps`), and `--pid` there means the tuned PID racer.
`python scripts/record.py --help` lists the perturbation flags (`--mass`, `--wind`, motor lag / delay).

## 2. Replay in the PyBullet window

```bash
python scripts/replay.py results/trajectories/hover_ppo_seed0.npz
python scripts/replay.py results/trajectories --speed 0.5 --loop --follow
```

One coloured drone per trajectory, the path drawn behind it, the target as a red sphere
(waypoints and gates too, if the trajectory has them). `--true-scale` draws the
Crazyflie at its real ~10 cm size instead of 3x. Close the window or press Ctrl+C to
quit. Without a display it falls back to headless mode (`--direct` forces it).

## 3. Render a GIF or MP4

```bash
python scripts/render_video.py results/trajectories/hover_ppo_seed0.npz --gif docs/media/hover_demo.gif --camera orbit
python scripts/render_video.py results/trajectories --mp4 compare.mp4 --width 960 --camera chase
```

Uses PyBullet's software renderer, so it works on a headless machine or in CI.
Options: `--camera fixed|chase|orbit`, `--fps` (15), `--width` (480), `--drone-scale`
(3, use 1 for true size), `--trail` seconds, `--max-sec`, `--no-plot` (hides the
distance-to-target inset), `--colors` (GIF palette size; lower = smaller file).
MP4 needs `imageio-ffmpeg` (the `viz` extra, included in `requirements.txt`).

`docs/media/hover_demo.gif` was made with the first command above (PPO hover policy,
seed 0, 480x360, 15 fps).

## 4. Interactive 3D viewer

```bash
python scripts/export_viewer.py results/trajectories --title "PPO vs PID" --standalone
```

This writes `viewer/data/*.json` (one per trajectory plus `index.json`) and, with
`--standalone`, `viewer/standalone.html`.

- **Single file:** double-click `viewer/standalone.html`. three.js, the viewer and the
  data are all inlined, so it works offline from the file system and can be emailed or
  hosted as one file (~1 MB).
- **Served folder:** `python -m http.server -d viewer 8000`, then open
  <http://localhost:8000>. Browsers block ES modules on `file://` pages, so `index.html`
  itself needs this little server. `?data=path/to/index.json` loads another export.
- You can also drag exported `.json` files onto the page, or use **Open JSON…**.

What it shows: orbit camera (drag to orbit, right-drag to pan, wheel to zoom), ground
grid (1 m lines, 25 cm minor lines, metre labels), each drone oriented by its recorded
quaternion (3x size, toggle to true size), a fading trail, targets / waypoints / gates,
play/pause, timeline scrubbing, 0.25–4x speed, a legend with live readouts (position,
error to target, tilt) and per-run metrics, and a distance-to-target plot with a moving
cursor (click it to seek). Dark mode via the button or `?dark`.

Keys: Space play/pause, ←/→ step one frame, Home restart, `[` / `]` speed,
S scale, F follow, R reset view, D dark mode, L loop.

Up to four controllers get fixed colours in this order: blue `#257de0`, orange
`#f47230`, green `#00b894`, yellow `#f2a600` (also used by `replay.py` and
`render_video.py`).

### Data format

`index.json`: `{"format": "quadrl-viewer", "version": 1, "title": ..., "files": [...]}`.
Each trajectory file holds `label, controller, seed, env, ctrl_freq, crashed, t, pos,
quat (x,y,z,w), target, dist, tilt, speed, metrics`, plus `waypoints` and `gates`
(`{"pos", "yaw", "size"}`) when the trajectory's `meta` has them. Rows are downsampled
to `--max-points` (3000).

### Vendored three.js

`vendor/three.module.min.js` is three.js r187 plus `OrbitControls` and the `Line2`
fat-line addons, bundled into one minified ES module with esbuild (no CDN at runtime).
See `vendor/three-entry.js` for the rebuild command; licence in `vendor/three.LICENSE`.
