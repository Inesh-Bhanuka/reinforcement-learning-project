# RL Quadcopter Racing

Training a quadcopter to hover, follow waypoints and race through gates with
reinforcement learning (PPO), making the policy robust with domain
randomisation, and running it on a Raspberry Pi in a hardware-in-the-loop
setup.

Everything is simulated in [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones)
(PyBullet physics, Crazyflie 2.x model). Policies are trained with
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and exported to ONNX for
on-device inference.

> **Status:** Phase 1 in progress. The hover environment and PPO training script are in place.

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
├── quadrl/                 # Python package
│   └── envs/
│       └── hover_env.py    # Phase 1: hover task (target-relative obs, shaped reward)
├── scripts/
│   ├── train_hover.py      # PPO training with eval checkpoints + TensorBoard
│   └── eval_hover.py       # roll out a trained policy, report tracking error
├── tests/                  # environment sanity checks (pytest)
├── docs/                   # design notes, figures for the write-up
├── models/                 # exported policies (ONNX), git-ignored
├── results/                # training runs and logs, git-ignored
├── requirements.txt
└── pyproject.toml
```

Planned additions: `quadrl/envs/waypoint_env.py`, `quadrl/envs/gate_race_env.py`,
`quadrl/randomization.py`, `quadrl/baselines/pid.py`, `scripts/export_onnx.py`,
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

_Coming soon: learning curves, PPO vs. PID tracking error, gate lap times, robustness
sweeps and Raspberry Pi latency measurements._

## License

MIT
