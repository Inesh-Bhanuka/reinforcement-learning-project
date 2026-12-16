# RL Quadcopter Racing

Training a quadcopter to hover, follow waypoints and race through gates with
reinforcement learning (PPO), making the policy robust with domain
randomisation, and running it on a Raspberry Pi in a hardware-in-the-loop
setup.

Everything is simulated in [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones)
(PyBullet physics, Crazyflie 2.x model). Policies are trained with
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and exported to ONNX for
on-device inference.

> **Status:** Phase 1 done (hover + waypoints, PID baseline, robustness sweep, visualiser). Next: gate racing.

<p align="center"><img src="docs/media/hover_demo.gif" width="480" alt="PPO policy taking off and holding a hover target in PyBullet"></p>

## Roadmap

| Phase | Goal | Deliverable |
|---|---|---|
| **1. Hover and waypoints** | PPO learns to take off, reach a target and hold it, then follow a sequence of waypoints | `HoverEnv`, `WaypointEnv`, trained policies, learning curves |
| **2. Gate racing** | A track of gates with a reward for progress along the track and speed | `GateRaceEnv`, lap times, track visualisations |
| **3. Domain randomisation** | Randomise mass, inertia, wind gusts and motor delay so the policy survives model mismatch | Robustness sweep: success rate vs. perturbation size |
| **4. Sim-to-Pi (HIL)** | Export the policy to ONNX, run inference on a Raspberry Pi, sim on the PC, exchange state and actions over the network | Latency histogram (p50/p99), closed-loop performance with real inference timing |
| **5. Write-up** | Compare against a PID baseline, record a demo video, document results | Plots, video, this README |

## Project structure

```
reinforcement-learning-project/
├── quadrl/                     # Python package
│   ├── envs/
│   │   ├── hover_env.py        # hover task (target-relative obs, shaped reward)
│   │   └── waypoint_env.py     # waypoint course built on HoverEnv (same obs)
│   ├── baselines/pid.py        # PID baseline wrapping gym-pybullet-drones' DSLPIDControl
│   ├── randomization.py        # mass, wind/gusts and motor-delay perturbations (any HoverEnv subclass)
│   ├── rollout.py              # controller protocol, episode rollout, trajectory format, metrics
│   └── viz.py                  # shared helpers for the visualisers
├── scripts/
│   ├── train_hover.py / train_waypoint.py     # PPO training (waypoint can fine-tune from hover)
│   ├── eval_hover.py / eval_waypoint.py       # evaluation
│   ├── compare_pid.py / robustness.py         # PPO vs PID, mass/wind sweep
│   ├── record.py               # roll out controllers -> trajectory .npz
│   ├── replay.py               # replay trajectories in the PyBullet GUI
│   ├── render_video.py         # headless GIF/MP4 rendering
│   └── export_viewer.py        # trajectories -> interactive 3D web viewer
├── viewer/                     # three.js flight viewer (vendored, no CDN)
├── models/                     # trained policies: hover_ppo, waypoint_ppo, waypoint_scratch_ppo
├── docs/figures, docs/media    # plots and demo GIF used in this README
├── tests/                      # pytest suite
└── results/                    # training runs, logs, trajectories (git-ignored)
```

Planned additions: `quadrl/envs/gate_race_env.py`, `scripts/export_onnx.py`,
`pi/` (inference server for the Raspberry Pi) and `scripts/hil_client.py`.

## Setup

Python 3.12 or newer.

```bash
git clone https://github.com/Inesh-Bhanuka/reinforcement-learning-project.git
cd reinforcement-learning-project
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest            # quick environment sanity checks
```

`gym-pybullet-drones` isn't published on PyPI, so it's installed directly from GitHub.
On Windows, PyBullet may need the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) to compile.

If `--subproc` training on Windows stops with `EOFError` or
`Unhandled exception caught in c10/util/AbortHandler.h`, the workers have most likely run out
of memory. `train_hover.py` limits OpenBLAS to one thread on Windows to keep each worker small
(about 0.3 GB instead of 1.2 GB on a 16-thread CPU); if it still happens, close other programs
or lower `--n-envs`.

## Phase 1: hover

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

### Train

```bash
python scripts/train_hover.py --timesteps 1000000 --n-envs 8 --subproc
tensorboard --logdir results
```

The best checkpoint by evaluation return is saved as `results/<run>/best_model.zip`.

### Evaluate

```bash
python scripts/eval_hover.py results/<run>/best_model.zip --gui
```

## Results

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
unless its setpoint is rate-limited (0.1 m reference governor); even then PPO is ~5× more accurate,
twice as fast to settle and ~30× smoother. Full details: [docs/figures/pid_comparison.md](docs/figures/pid_comparison.md).

### Robustness: mass and wind

![Robustness sweep](docs/figures/robustness.png)

PPO was trained only on nominal dynamics. Within the actuator band (mass 0.95–1.05×) it degrades
gracefully, but with no integral action its hover error grows roughly linearly with wind
(8 / 16 / 24 cm at 0.5 / 1.0 / 1.5 m/s²), where the PID's integrator holds it to a few cm. Beyond ±10% mass
the ±5% RPM action space physically can't hold altitude for either clipped controller. This is
the motivation for Phase 3 (domain randomisation, and possibly an error-history input).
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
complete any. The from-scratch policy ends up slightly more reliable but slower. Single training seed each,
so treat the gap as indicative.

## Visualise flights

```bash
# 1. record trajectories (PPO and PID, hover or waypoint course)
python scripts/record.py --model "PPO=models/hover_ppo.zip" --pid --seeds 0-2
python scripts/record.py --env waypoint --model "PPO=models/waypoint_scratch_ppo.zip" --pid --seeds 47

# 2a. interactive 3D viewer: one self-contained HTML file, opens by double-click
python scripts/export_viewer.py results/trajectories/hover_ppo_seed0.npz results/trajectories/hover_pid_seed0.npz --title "PPO vs PID" --standalone
#     -> viewer/standalone.html  (orbit, play/scrub, speed, live distance plot)

# 2b. replay in the PyBullet GUI
python scripts/replay.py results/trajectories --speed 0.5 --loop --follow

# 2c. render a GIF/MP4 (headless)
python scripts/render_video.py results/trajectories/hover_ppo_seed0.npz --gif out.gif --camera orbit
```

See [viewer/README.md](viewer/README.md) for details.

## License

MIT
