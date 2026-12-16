# RL Quadcopter Racing

**A quadcopter that learns to hover, follow waypoints and race through gates with PPO, made robust with
domain randomisation and benchmarked against tuned PID controllers.**

[![CI](https://github.com/Inesh-Bhanuka/reinforcement-learning-project/actions/workflows/ci.yml/badge.svg)](https://github.com/Inesh-Bhanuka/reinforcement-learning-project/actions/workflows/ci.yml)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

<p align="center"><img src="docs/media/race_demo.gif" width="440" alt="PPO racer and PID racer flying two laps of a figure-8 gate track"> <img src="docs/media/hover_demo.gif" width="440" alt="PPO policy taking off and holding a hover target in PyBullet"></p>

Everything is simulated in [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones)
(PyBullet physics, Crazyflie 2.x model). Policies are trained with
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3); the next phase exports them to ONNX and runs
them on a Raspberry Pi in a hardware-in-the-loop setup.

> **Status:** Phases 1–3 done: hover and waypoints, a PID baseline, a visualiser, a robust and smooth policy trained with domain randomisation, and a gate racer. Next: ONNX on the Raspberry Pi.

## Highlights

- **Hover, PPO vs PID:** with the same actuator limits, PPO is 4–5× more accurate than a rate-limited PID, twice as
  fast to settle and 4–28× smoother (3 training seeds: error 0.38 ± 0.09 cm, settle 1.43 ± 0.02 s).
- **Robust to model mismatch:** domain randomisation plus an error-integral input take the crash rate over a
  28-cell mass × wind grid from 61% to **0%** (mean error 4.1 cm); the ablation shows that **randomisation makes the
  policy survive, the error integral is what removes the wind-driven offset.**
- **Smooth motor commands:** physical-unit action-rate and jerk penalties cut the command change per step from 20.4%
  to 0.32 ± 0.23% of hover RPM (3 training seeds) with 0% crashes on the grid and 1.7 ± 0.2 cm mean error.
- **Gate racing:** the PPO racer finishes every race and is **on par with a tuned PID: 2–4% slower on average over 3
  training seeds**, with **3–4× smoother motor commands**. Warm-starting from the hover policy is what makes it work:
  no from-scratch seed finishes a figure-8 race.
- **Honest open problem:** under mild perturbation no racer is reliable yet (see [Phase 2](#phase-2-gate-racing)).

## Contents

- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [Phase 1: hover and waypoints](#phase-1-hover-and-waypoints)
- [Phase 2: gate racing](#phase-2-gate-racing)
- [Phase 3: robust hover](#phase-3-robust-hover)
- [Reproducing the results](#reproducing-the-results)
- [Visualise flights](#visualise-flights)
- [Development](#development)
- [Roadmap](#roadmap)
- [License](#license)

## Quick start

Python 3.12 or newer.

```bash
git clone https://github.com/Inesh-Bhanuka/reinforcement-learning-project.git
cd reinforcement-learning-project
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # the package (editable) with all extras
pytest -q                         # environment, baseline and regression checks (~20 s)
```

`requirements.txt` installs the project in editable mode with every extra; for a lighter install use
`pip install -e .` (training and evaluation only) or pick extras: `pip install -e ".[viz,dev]"`
(`viz`: GIF/MP4 rendering, `onnx`: ONNX export, `dev`: pytest, ruff, mypy, pre-commit).

Then fly a committed policy against the PID baseline and open it in the 3D viewer:

```bash
python scripts/record.py --model "PPO=models/hover_ppo.zip" --pid --seeds 0
python scripts/export_viewer.py results/trajectories --title "PPO vs PID" --standalone   # -> viewer/standalone.html
```

`gym-pybullet-drones` isn't published on PyPI, so it's installed directly from GitHub.
On Windows, PyBullet may need the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) to compile.

If `--subproc` training on Windows stops with `EOFError` or
`Unhandled exception caught in c10/util/AbortHandler.h`, the workers have most likely run out
of memory. The training scripts limit OpenBLAS to one thread on Windows to keep each worker small
(about 0.3 GB instead of 1.2 GB on a 16-thread CPU); if it still happens, close other programs
or lower `--n-envs`.

## Project structure

```
reinforcement-learning-project/
├── quadrl/                        # Python package
│   ├── envs/
│   │   ├── hover_env.py           # hover task (target-relative obs, shaped reward)
│   │   ├── waypoint_env.py        # waypoint course built on HoverEnv (same obs)
│   │   ├── robust_env.py          # RobustHoverEnv / RobustWaypointEnv: ±25% authority, 48 Hz, error integral
│   │   └── gate_race_env.py       # gate tracks (circle, figure8), lap timing, progress/time reward
│   ├── baselines/
│   │   ├── pid.py                 # PID baseline wrapping gym-pybullet-drones' DSLPIDControl
│   │   └── race_pid.py            # PID gate racer (speed-planned setpoints through gate centres)
│   ├── randomization.py           # mass, wind/gusts, motor lag/delay, thrust spread, sensor noise
│   ├── rollout.py                 # controller protocol, episode rollout, trajectory format, metrics
│   ├── warmstart.py               # load a policy into a wider observation (new inputs start at zero)
│   ├── viz.py                     # shared helpers for the visualisers
│   ├── plotting.py                # shared figure style
│   └── _platform.py               # Windows OpenBLAS thread limit (runs before NumPy loads)
├── scripts/
│   ├── train_hover.py / train_waypoint.py      # PPO training (waypoint can fine-tune from hover)
│   ├── train_robust.py            # domain-randomised training with a curriculum (--smooth)
│   ├── train_race.py              # gate racing: warm start from the smooth hover policy
│   ├── eval_hover.py / eval_waypoint.py / eval_robust.py / eval_race.py   # evaluation, checkpoint selection
│   ├── compare_pid.py / robustness.py          # PPO vs PID, mass/wind and motor-dynamics sweeps
│   ├── plot_*.py / aggregate_seeds.py          # figures and multi-seed tables in docs/figures
│   ├── record.py                  # roll out controllers -> trajectory .npz
│   ├── replay.py                  # replay trajectories in the PyBullet GUI
│   ├── render_video.py            # headless GIF/MP4 rendering
│   ├── export_viewer.py           # trajectories -> interactive 3D web viewer
│   └── dev/                       # regression snapshot and throughput benchmark
├── viewer/                        # three.js flight viewer (vendored, no CDN)
├── models/                        # trained policies: hover_ppo, hover_robust_ppo, hover_smooth_ppo, waypoint_*, race_*
├── docs/                          # design notes, figures/ (plots, result tables), media/ (demo GIFs)
├── tests/                         # pytest suite (+ data/ reference rollouts)
├── results/                       # training runs, logs, trajectories (git-ignored)
├── pyproject.toml                 # package metadata, dependencies, ruff / mypy / pytest config
└── requirements.txt               # -e .[viz,onnx,dev]
```

## Phase 1: hover and waypoints

### The environment

`quadrl.envs.HoverEnv` extends gym-pybullet-drones' `BaseRLAviary`:

- **Action:** 4 motor commands in `[-1, 1]`, mapped to ±5% around hover RPM.
- **Observation:** position *relative to the target*, roll/pitch/yaw, linear and angular
  velocity, plus the last 0.5 s of actions. Target-relative position means the same policy
  shape carries straight over to waypoints and gates.
- **Reward:** `exp(-2·distance)` for closing in on the target, with small penalties for
  tilt, spin rate and jerky actions, and −10 for a crash.
- **Episode:** 8 s at 30 Hz control (240 Hz physics). Random start position each episode.
  Ends early on leaving the arena, flipping past 60°, or hitting the ground.

### Hover (PPO, 1M steps)

![Hover training curve](docs/figures/hover_training_curve.png)

The policy flies the full episode from ~150k steps; return plateaus near 210 (best 212 at 860k).
Rolled out for 15 s (nearly twice the training horizon) from 20 random starts it never crashes,
settles within 10 cm in ~1.4 s and then holds the target to ~3 mm.

### PPO vs PID

![PPO vs PID](docs/figures/pid_comparison.png)

| Controller | Settle time [s] | Steady-state error [cm] | Max tilt [deg] | Crash rate | Action smoothness |
|---|---|---|---|---|---|
| **PPO** | 1.41 ± 0.14 | **0.32 ± 0.03** | 9.4 ± 2.7 | 0% | **0.032** |
| PID, same ±5% RPM authority | 3.01 ± 0.37 | 1.76 ± 0.45 | 5.2 ± 2.0 | 0% | 0.920 |
| PID, full motor authority | **0.96 ± 0.41** | 1.95 ± 0.32 | 27.2 ± 11.1 | 5% | 1.567 |

20 seeds, 15 s episodes. With the same actuator limits as the agent, the stock PID crashes every time
unless its setpoint is rate-limited (0.1 m reference governor); even then PPO is 4–5× more accurate,
twice as fast to settle and 4–28× smoother (3 training seeds: error 0.38 ± 0.09 cm, settle 1.43 ± 0.02 s). Full details: [docs/figures/pid_comparison.md](docs/figures/pid_comparison.md).

### Robustness: mass and wind

![Robustness sweep](docs/figures/robustness.png)

PPO was trained only on nominal dynamics. Within the actuator band (mass 0.95–1.05×) it degrades
gracefully, but with no integral action its hover error grows roughly linearly with wind
(8 / 16 / 24 cm at 0.5 / 1.0 / 1.5 m/s²), where the PID's integrator holds it to a few cm. Beyond ±10% mass
the ±5% RPM action space physically can't hold altitude for either clipped controller. This is
the motivation for [Phase 3](#phase-3-robust-hover) (domain randomisation, and possibly an error-history input).
Tables: [docs/figures/robustness.md](docs/figures/robustness.md).

### Waypoints

![Waypoint learning curves](docs/figures/waypoint_learning_curve.png)
![Waypoint flight](docs/figures/waypoint_trajectory.png)

| Policy (50 courses, 224 waypoints) | Waypoints reached | Courses completed | Time to finish | Crash rate |
|---|---|---|---|---|
| Fine-tuned from hover | 92.4% | 90% | **8.5 s** | 10% |
| From scratch | **96.0%** | **94%** | 10.9 s | **6%** |
| Hover policy, zero-shot | 32.6% | 12% | 7.0 s | 88% |

Fine-tuning from the hover policy (critic re-initialised, exploration noise raised) gives a large head
start: it completes courses from the first evaluation, while the from-scratch run needs ~250k steps to
complete any. The from-scratch policy ends up more reliable but slower. A 3-seed re-run (with a reconstructed fine-tune recipe)
shows the same direction with a larger gap: from scratch reaches 97.5 ± 3.0% of waypoints vs 71.6 ± 20.2% for
the fine-tune, which finishes faster (7.7 vs 10.0 s). See [docs/figures/seeds_summary.md](docs/figures/seeds_summary.md).

## Phase 2: gate racing

`GateRaceEnv` builds on the robust stack of [Phase 3](#phase-3-robust-hover) (it was built after it). Gates are
0.6 m square openings on two tracks (a 6-gate circle and a 6-gate figure-8, 2 laps). A gate counts only when the
drone crosses its plane inside the opening, in the right direction; touching the frame is a crash. The reward is
progress towards the next gate, a one-off bonus per gate and a time cost every step. It is built so that
**finishing faster always scores higher** and crashing early never pays. The racer is warm-started from the smooth
hover policy: the 5 new racing inputs (next gate's heading, gate after next) start with zero weights.

![Race tracks](docs/figures/race_track.png)

| Track | Controller | Finished | 2-lap time | Command change per step |
|---|---|---|---|---|
| circle | **PPO racer** (3 seeds) | 100 / 100 / 100% | 9.92 ± 0.50 s | **2.0 ± 0.5%** |
| circle | PID racer | 100% | **9.57 s** | 7.0% |
| circle | PPO from scratch (3 seeds) | 80 / 0 / 0% | 22.5 s (1 seed) | – |
| figure8 | **PPO racer** (3 seeds) | 100 / 100 / 100% | 12.30 ± 0.24 s | **1.7 ± 0.4%** |
| figure8 | PID racer | 100% | **12.02 s** | 6.8% |
| figure8 | PPO from scratch (3 seeds) | 0 / 0 / 0% | – | – |

20 races per track per seed, nominal dynamics, top speeds about 2.5–2.9 m/s. Each seed's checkpoint is chosen by the same
selection run (15 races per track); from-scratch runs were stopped at 1.25M steps.

![Race times over seeds](docs/figures/race_times_seeds.png)

![Race learning curve over seeds](docs/figures/race_learning_curve_seeds.png)

- The PPO racer finishes every race and is **on par with a tuned PID: 2–4% slower on average over 3 training seeds**, with a
  seed-to-seed spread as large as the gap (one seed beats the PID on the circle), and **3–4× smoother motor commands**.
- **Warm-starting from the hover policy is what makes it work.** Every fine-tuned seed finishes 100% of races on both tracks.
  With the same budget, no from-scratch seed finishes a figure-8 race and only one finishes circle races (2.3× slower). The hover policy alone, with no racing training, crashes after about 3 gates.
- **Open problem:** under mild perturbation (mass ±10%, wind ≤ 0.5 m/s², motor lag), no controller is reliable: over
  3 training seeds the PPO racer finishes 47 ± 25% of circle and 23 ± 32% of figure-8 races (PID 40% and 10%). The learning curve shows the same
  thing: performance dropped once training reached the full randomisation. Robust racing at speed is the next thing to fix.

Details and caveats: [docs/racing_notes.md](docs/racing_notes.md); tables:
[docs/figures/race_results.md](docs/figures/race_results.md) (nominal),
[docs/figures/race_results_dr.md](docs/figures/race_results_dr.md) (perturbed).

## Phase 3: robust hover

The Phase 1 sweep exposed three problems: the ±5% RPM action range can't hold altitude beyond ±10% mass,
the policy has no integral action so wind pushes it off target, and the motor-delay model (whole 33 ms
control steps) was too coarse to tell controllers apart. `RobustHoverEnv` fixes each:

- **±25% RPM authority** (0.56–1.56× hover thrust, still inside the Crazyflie's max RPM) and **48 Hz** control.
- **Error-integral observation**: a leaky (4 s), clipped integral of position error, so the policy can learn to cancel steady forces.
- **Physics-rate motor model** (240 Hz): first-order rotor lag and pure delay, plus per-motor thrust spread and sensor noise.
- **Domain randomisation with a curriculum**: mass 0.8–1.2×, wind 0–1.5 m/s² plus gusts, motor lag 0–50 ms,
  delay 0–17 ms. The policy is never told the sampled values. 4M steps, plus an otherwise identical run without the integral as an ablation.

![Robust training curve](docs/figures/robust_training_curve.png)

### Mass × wind (28 cells, 10 seeds each)

![Phase 3 robustness sweep](docs/figures/robustness_phase3.png)

| Controller | Crash rate | Mean error | Worst cell |
|---|---|---|---|
| PPO nominal (±5%) | 61% | 16.6 cm* | 33 cm |
| **PPO robust** (±25%, integral) | **0%** | **4.1 cm** | **8.0 cm** |
| PPO robust, no integral | 0% | 9.6 cm | 18.5 cm |
| PID ±5% | 79% | 5.0 cm* | 11.7 cm |
| PID ±25% (same authority as robust PPO) | 0% | 6.1 cm | 21.2 cm |
| PID, full motor authority | 2.5% | 3.4 cm | 5.7 cm |

\* averaged over surviving episodes only.

At nominal mass, the robust policy's error barely moves with wind (2.7 → 3.7 cm from 0 to 1.5 m/s²), while
the nominal policy's grows from 0.3 to 23.9 cm. The ablation shows the split: **randomisation makes the policy
survive, the error integral is what removes the wind-driven offset.** Tables:
[docs/figures/robustness_phase3.md](docs/figures/robustness_phase3.md).

### Motor lag and delay

![Motor dynamics sweep](docs/figures/robustness_phase3_motor.png)

The robust policy never crashed from 0–50 ms rotor lag or 0–33 ms delay, which is beyond its 17 ms training
range. The nominal policy and the clipped PID start failing at 20–30 ms of lag, and so does the full-authority PID:
more motor authority alone doesn't buy robustness.

### The cost of robustness

On a perfect nominal hover the robust policy is less precise (2.75 cm vs 0.32 cm, settle 2.5 s vs 1.4 s) and its motor
commands are much rougher. With a realistic 20–30 ms motor lag, the conditions it trained on, its error drops to 1.0 cm.
Before running it on real hardware it needs a stronger smoothness penalty or an action filter.
The robust policy and its no-integral ablation were trained with one seed; the smooth policy below has 3.
Design notes, full tables and caveats: [docs/phase3_notes.md](docs/phase3_notes.md).

### Smoother robust policy

The first robust policy chattered: its commands changed by about 20% of hover RPM every step. Adding action-rate,
jerk and body-rate penalties (in physical units), plus a small precision bonus near the target, and retraining
from scratch fixed it without giving up robustness (3 training seeds, mean ± std; `hover_smooth_ppo.zip` is seed 0):

| Controller | Grid crashes | Grid mean error | Calm-air error | Settle time | Command change per step |
|---|---|---|---|---|---|
| PPO robust | 0% | 4.1 cm | 2.75 cm | 2.53 s | 20.4% |
| **PPO smooth**, 3 seeds | **0%** | **1.7 ± 0.2 cm** | 0.70 ± 0.09 cm | **1.30 ± 0.26 s** | **0.32 ± 0.23%** |
| PID ±25% | 0% | 6.1 cm | 1.61 cm | 2.94 s | 8.1% |

![Smoothness comparison](docs/figures/smoothness_comparison.png)

![Hover results over 3 training seeds](docs/figures/hover_seeds_summary.png)

Fine-tuning the chattering policy with the same penalties recovered precision but stayed 7–90× rougher than
training from scratch: once a policy has learned to chatter, it rarely unlearns it. The smooth policy also has 0% crashes
from 0–50 ms motor lag and 0–33 ms delay. Details: [docs/smoothness_notes.md](docs/smoothness_notes.md),
sweep figures [docs/figures/robustness_phase3b.png](docs/figures/robustness_phase3b.png) and
[docs/figures/robustness_phase3b_motor.png](docs/figures/robustness_phase3b_motor.png), tables
[docs/figures/robustness_phase3b.md](docs/figures/robustness_phase3b.md).

## Reproducing the results

All commands run from the repository root; add `--subproc` to train with one process per environment.
Training writes to `results/<run>_<timestamp>/` (`best_model.zip`, `final_model.zip`, TensorBoard logs:
`tensorboard --logdir results`). The committed policies in `models/` are what the tables above were measured on.

| Result | Command |
|---|---|
| Hover policy (1M steps) | `python scripts/train_hover.py --timesteps 1000000 --n-envs 8 --subproc` |
| Evaluate a hover policy | `python scripts/eval_hover.py results/<run>/best_model.zip --gui` |
| Waypoints, fine-tuned / from scratch | `python scripts/train_waypoint.py --init-from models/hover_ppo.zip` / `python scripts/train_waypoint.py` |
| Waypoint table | `python scripts/eval_waypoint.py` |
| PPO vs PID (Phase 1) | `python scripts/compare_pid.py --seeds 20` |
| Mass × wind sweep (Phase 1) | `python scripts/robustness.py --seeds 10 --workers 2` |
| Robust hover policy (+ ablation) | `python scripts/train_robust.py --subproc` (`--no-integral`) |
| Smooth robust policy | `python scripts/train_robust.py --smooth --name hover_smooth_scratch_ppo --subproc` |
| Robust checkpoint selection | `python scripts/eval_robust.py results/<run>/checkpoints/*.zip --workers 4` |
| Phase 3 sweeps | `python scripts/robustness.py --preset phase3` (`--preset phase3b` with the smooth policy) |
| Gate racer | `python scripts/train_race.py --init-from models/hover_smooth_ppo.zip --subproc` |
| Race tables (nominal / perturbed) | `python scripts/eval_race.py` / `python scripts/eval_race.py --dr` |
| Multi-seed tables and figures | `python scripts/aggregate_seeds.py --from-data docs/figures/seeds_data.json` |

Each script's `--help` lists its options and the outputs it writes; the exact recipes behind each figure are in the
notes linked from [docs/README.md](docs/README.md).

## Visualise flights

```bash
# 1. record trajectories (PPO and PID, hover or waypoint course)
python scripts/record.py --model "PPO=models/hover_ppo.zip" --pid --seeds 0-2
python scripts/record.py --env waypoint --model "PPO=models/waypoint_scratch_ppo.zip" --pid --seeds 47
#    hard case: 1.1x mass + 1.0 m/s^2 wind, nominal vs robust PPO vs PID (the viewer draws the wind arrow)
python scripts/record.py --model "PPO nominal=models/hover_ppo.zip" --robust-model "PPO robust=models/hover_robust_ppo.zip" --pid-robust --mass 1.1 --wind 1.0 --seeds 0 --episode-len 15 --prefix windy

#    gate race on the figure-8, PPO racer vs PID racer
python scripts/record.py --env race --track figure8 --model "PPO racer=models/race_ppo.zip" --pid --seeds 0

# 2a. interactive 3D viewer: one self-contained HTML file, opens by double-click
python scripts/export_viewer.py results/trajectories/hover_ppo_seed0.npz results/trajectories/hover_pid_seed0.npz --title "PPO vs PID" --standalone
#     -> viewer/standalone.html  (orbit, play/scrub, speed, live distance plot)

# 2b. replay in the PyBullet GUI
python scripts/replay.py results/trajectories --speed 0.5 --loop --follow

# 2c. render a GIF/MP4 (headless)
python scripts/render_video.py results/trajectories/hover_ppo_seed0.npz --gif out.gif --camera orbit
```

See [viewer/README.md](viewer/README.md) for details.

## Development

```bash
pip install -e ".[viz,dev]"
pre-commit install                    # ruff + ruff-format and file hygiene on every commit
ruff check . && ruff format --check . # lint, formatting
mypy                                  # type-check the quadrl package
pytest -q                             # unit tests + fast behavioural regression check
python scripts/dev/regression_snapshot.py --check <snapshot.json>   # full regression check
python scripts/dev/benchmark.py       # environment steps per second
```

`tests/test_regression.py` rolls out every committed policy and the PID baselines (nominal and with fixed-seed
domain randomisation) for a few steps and compares observations, actions and rewards with stored reference
rollouts, so a refactor that changes behaviour fails the tests. Save a full snapshot with
`scripts/dev/regression_snapshot.py --out <snapshot.json>` before a change and `--check` it afterwards for a
bit-exact comparison of complete episodes and every model's predictions. CI runs ruff, mypy and pytest on Python
3.12 and 3.13.

## Roadmap

| Phase | Goal | Deliverable | Status |
|---|---|---|---|
| **1. Hover and waypoints** | PPO learns to take off, reach a target and hold it, then follow a sequence of waypoints | `HoverEnv`, `WaypointEnv`, trained policies, learning curves | Done |
| **2. Gate racing** | A track of gates with a reward for progress along the track and speed | `GateRaceEnv`, lap times, track visualisations | Done (robust racing under perturbation is open) |
| **3. Domain randomisation** | Randomise mass, inertia, wind gusts and motor delay so the policy survives model mismatch | Robustness sweep: success rate vs. perturbation size | Done |
| **4. Sim-to-Pi (HIL)** | Export the policy to ONNX, run inference on a Raspberry Pi, sim on the PC, exchange state and actions over the network | Latency histogram (p50/p99), closed-loop performance with real inference timing | Next |
| **5. Write-up** | Compare against a PID baseline, record a demo video, document results | Plots, video, this README | In progress |

Planned for Phase 4: `scripts/export_onnx.py`, `pi/` (inference server for the Raspberry Pi) and
`scripts/hil_client.py`.

## License

[MIT](LICENSE) © Inesh Bhanuka
