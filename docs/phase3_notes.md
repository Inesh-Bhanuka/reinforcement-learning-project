# Phase 3 notes: robust hover

Working notes for the README. Code: `quadrl/envs/robust_env.py`, `quadrl/randomization.py`,
`scripts/train_robust.py`, `scripts/robustness.py --preset phase3`.

## What was wrong after Phase 1

1. **No thrust headroom.** Actions were ±5% around hover RPM (0.90–1.10× hover thrust), so beyond
   about ±10% mass no clipped controller could hold altitude.
2. **No integral action.** The PPO policy is a memoryless map from state to motor commands. Under a
   steady force its hover error grows roughly linearly with the force (8 / 16 / 24 cm at 0.5 / 1 / 1.5 m/s² wind).
3. **Too coarse a motor model.** The only latency model was "execute the command from N control steps
   ago", and one step is 33 ms. That one step crashed every controller, so the test could not tell them apart.

## Design

### Wider action authority: `action_scale = 0.25`
`rpm = HOVER_RPM · (1 + s·a)`, `a ∈ [-1, 1]`. `HoverEnv` keeps `s = 0.05`, computed with exactly the library's
expression, so `models/hover_ppo.zip` and the Phase 1 sweep reproduce bit for bit.
`RobustHoverEnv` uses `s = 0.25`, i.e. 0.75–1.25× hover RPM = **0.56–1.56× hover thrust**:

* At 1.2× mass, hover needs 1.2× thrust (1.095× RPM), which leaves ~30% thrust for attitude and
  altitude control. At 0.8× it needs 0.8× thrust, well above the 0.56× floor.
* The command stays inside the CF2X's `MAX_RPM` (1.5× hover RPM, a thrust-to-weight ratio of 2.25). Full
  authority is not needed, and a bounded band keeps the policy from learning bang-bang motor commands.
* PPO's initial exploration std is lowered (`log_std_init = -1`, about ±9% RPM). Otherwise a random
  policy with ±25% RPM flips the drone at once.

For fairness, the sweep includes the PID clipped to the **same ±25%** band ("PID ±25%"). The Phase 1
"PID ±5%" and the full-authority PID are kept alongside it.

### Error-integral observation
`ErrorIntegralMixin`, used by both `RobustHoverEnv` and `RobustWaypointEnv`:

    I ← exp(-dt/4 s) · I + dt · clip(p − p_target, ±0.2 m)

This is appended to the observation, normalised by its bound (0.2 m × 4 s) so each entry lies in [-1, 1]:

* **Leaky** (4 s time constant), so the state is bounded and old disturbances are forgotten.
* **Error clipped at 0.2 m**, so a 1 m approach does not wind the integrator up.
* **Reset every episode.** When the target jumps (a waypoint advance), the integral is multiplied by
  `integral_keep_on_target_change` (default 0 = reset; set it to 1 to carry the wind estimate across waypoints).
* Optional `error_history=k` appends the last k position errors as well (off by default).

Observation: HoverEnv's 12 kinematic entries + a 0.5 s action buffer (24 × 4 at 48 Hz) + 3 integral entries = **111**.

### 48 Hz control
`RobustHoverEnv` steps at 48 Hz (5 physics steps per action) instead of 30 Hz (8). This cuts the
controller's own sample-and-hold latency from 33 ms to 21 ms, which matters once motors lag. The
nominal PPO and "PID ±5%" still run at 30 Hz. "PID ±25%" and "PID full" run at 48 Hz, so the PIDs
that sit next to the robust policy are not handicapped.

### Motor dynamics at physics-step resolution (240 Hz, 4.2 ms)
Implemented in `RandomizationMixin._physics`, so they run every physics step:

* `motor_delay_phys`: a pure transport delay of N physics steps (the motors start at hover RPM).
* `motor_tau`: a first-order lag on rotor speed, `rpm += (cmd − rpm)(1 − e^(−dt/τ))`. Crazyflie motors are roughly 20–30 ms.
* `motor_efficiency`: a thrust factor per motor (applied as `rpm·√eff`), covering thrust-coefficient error and motor spread.
* `obs_noise`: Gaussian noise on the 12 kinematic observation entries (σ = 5 mm, 0.01 rad, 2 cm/s, 0.05 rad/s).

The Phase 1 `motor_delay_steps` (whole control steps) still works unchanged. Old configs draw the same
mass, wind and delay values for a given seed, because the new parameters are drawn after the old ones.

### Training distribution (`ROBUST_TRAIN_CONFIG`)
Each parameter is drawn per episode, and the policy is never told the values:

| Parameter | Range |
|---|---|
| mass (inertia scaled with it) | 0.8–1.2× |
| constant wind | 0–1.5 m/s², random horizontal heading |
| gusts | OU process, σ = 0.2 m/s², τ = 0.5 s |
| motor lag τ | 0–50 ms |
| motor delay | 0–4 physics steps (0–17 ms) |
| per-motor thrust factor | 0.95–1.05 |
| observation noise | on (σ above) |

Curriculum: every range starts at 30% of its width and widens linearly to full over the first 25% of training.
The eval env always uses the full ranges.

## Training

`python scripts/train_robust.py` (defaults): PPO, 8 envs (DummyVecEnv, 1 CPU per run), 4096 samples
per update, batch 512, 10 epochs, lr 3e-4, γ 0.99, MLP 128-128 for both actor and critic,
`log_std_init = -1`, **4M steps per run, ~60 min per run** at about 1100 fps. The ablation
(`--no-integral`, which drops the integral observation and leaves everything else the same, seed 0)
trained in parallel with the same budget.

![training curves](figures/robust_training_curve.png)

* Both runs survive whole episodes from about 0.4M steps. Eval return plateaus near 310 with the
  integral and near 280 without it.
* **Model choice:** the committed models are the *final* checkpoints (4M), not EvalCallback's `best_model`.
  That best model was picked from only 10 noisy episodes (at 1.15M steps).
* I re-checked both checkpoints on 40 fresh episodes from the full training distribution (15 s each):

| Checkpoint | Crash rate | Mean error |
|---|---|---|
| final | 2/40 | 3.0 cm |
| best | 3/40 | 2.7 cm |
| ablation, final | 0/40 | 6.8 cm |
| ablation, best | 1/40 | 5.5 cm |

* `models/hover_robust_ppo.zip` and `models/hover_robust_noint_ppo.zip`

## Results (`scripts/robustness.py --preset phase3`, 10 seeds per cell, 15 s episodes)

Full tables: [figures/robustness_phase3.md](figures/robustness_phase3.md).
Figures: `figures/robustness_phase3.png` (mass × wind) and `figures/robustness_phase3_motor.png` (motor lag and delay).
The Phase 1 sweep is unchanged: `robustness.py` with the default `--preset phase1` reproduces
`figures/robustness.md` exactly.

### Mass × wind grid (28 cells, nominal motors)

| Controller | Crash rate (all cells) | Cells with no crash | Mean error over cells | Worst cell |
|---|---|---|---|---|
| PPO nominal (±5%, 30 Hz) | 61% | 14 / 28 | 16.6 cm* | 33 cm |
| **PPO robust** (±25%, 48 Hz, integral) | **0%** | **28 / 28** | **4.1 cm** | **8.0 cm** (0.8×, any wind) |
| PPO robust, no integral (ablation) | 0% | 28 / 28 | 9.6 cm | 18.5 cm |
| PID ±5% (30 Hz) | 79% | 9 / 28 | 5.0 cm* | 11.7 cm* |
| PID ±25% (48 Hz) | 0% | 28 / 28 | 6.1 cm | 21.2 cm (1.2×, 1.5 m/s²) |
| PID full authority (48 Hz) | 2.5% (0.8× only) | 24 / 28 | 3.4 cm | 5.7 cm |

\* Averaged only over the episodes that did not crash, so the mean is flattering.

**Wind** (nominal mass, error at 0 / 0.5 / 1 / 1.5 m/s²):

| Controller | 0 | 0.5 | 1 | 1.5 m/s² |
|---|---|---|---|---|
| PPO nominal | 0.3 | 8.0 | 15.9 | 23.9 cm |
| PPO robust, no integral | 4.6 | 4.8 | 6.3 | 9.0 cm |
| **PPO robust** | 2.7 | 2.8 | 3.1 | **3.7 cm** |
| PID ±25% | 1.6 | 2.3 | 4.4 | 9.6 cm |
| PID full | 1.5 | 1.9 | 2.9 | 3.9 cm |

The integral observation does what it was meant to do. Error grows by only 1 cm from no wind to
1.5 m/s², where the Phase 1 policy grew by 24 cm. Without the integral, randomisation alone still
makes the policy survive everywhere, but it settles for a disturbance-dependent offset that is twice
as large. That is the clearest ablation result: 9.6 vs 4.1 cm averaged over the grid, and 18.5 vs
8.0 cm worst case.

### Motor dynamics (nominal mass, no wind), crash rate / error

| Controller | τ 0 | 10 | 20 | 30 | 50 ms | delay 0 | 4 | 8 | 17 | 33 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| PPO nominal | 0% / 0.3 | 0% / 0.3 | 0% / 1.6 | 40% / 2.7 | 100% | 0% / 0.3 | 0% / 0.3 | 0% / 0.4 | 0% / 1.8 | 100% |
| **PPO robust** | 0% / 2.7 | 0% / 1.4 | 0% / 1.0 | 0% / 1.0 | **0% / 1.1** | 0% / 2.7 | 0% / 1.8 | 0% / 1.0 | 0% / 1.1 | **0% / 1.4** |
| PPO robust, no integral | 0% / 4.6 | 0% / 3.8 | 0% / 3.0 | 0% / 2.4 | 0% / 2.5 | 0% / 4.6 | 0% / 4.4 | 0% / 4.0 | 0% / 2.7 | 0% / 3.8 |
| PID ±5% | 0% / 1.7 | 0% / 1.8 | 50% / 2.1 | 100% | 100% | 0% / 1.7 | 0% / 1.8 | 0% / 1.9 | 60% / 2.0 | 100% |
| PID ±25% | 0% / 1.6 | 0% / 1.5 | 0% / 1.5 | 0% / 1.5 | 0% / 1.5 | 0% / 1.6 | 0% / 1.5 | 0% / 1.7 | 0% / 1.6 | 0% / 1.9 |
| PID full | 0% / 1.5 | 0% / 1.3 | 20% / 1.1 | 90% / 1.0 | 100% | 0% / 1.5 | 0% / 1.3 | 0% / 1.4 | 0% / 1.4 | 90% / 1.4 |

Errors are in cm. In the motor figure the PPO robust crash line (0%) sits under the PID ±25% line.

* **Phase 1's "every controller crashes" result came from the 33 ms whole-step delay model,** plus 30 Hz control.
  With physics-step resolution, the nominal policy tolerates a realistic Crazyflie lag (τ ≈ 20 ms) and up to
  17 ms of delay. It fails from τ = 30 ms or 33 ms of delay upwards.
* The robust PPO and the ±25% PID survive the whole sweep, including τ = 50 ms and 33 ms of delay.
  Both are outside the policy's training range (≤ 50 ms and ≤ 17 ms).
* Full-authority PID fails at large lag. Its aggressive full-range commands go unstable once the motors
  can't follow them, so more authority is not automatically more robust.

### What robustness costs on the nominal hover (`compare_pid.py --robust-model`, 20 seeds)

| Controller | Settle time | Mean error | Max tilt | Crash rate | Action smoothness¹ |
|---|---|---|---|---|---|
| PPO nominal | **1.41 ± 0.14 s** | **0.32 ± 0.03 cm** | 9.4° | 0% | **0.032** |
| PPO robust | 2.53 ± 0.93 s | 2.75 ± 0.18 cm | 15.6° | 0% | 4.07 |
| PID ±25% (48 Hz) | 2.94 ± 0.35 s | 1.61 ± 0.38 cm | 2.7° | 0% | 1.62 |
| PID ±5% (30 Hz) | 3.01 ± 0.37 s | 1.76 ± 0.45 cm | 5.2° | 0% | 0.92 |

¹ Mean |Δaction| per control step, in units of 5% hover RPM.

On the nominal system the robust policy is about **9× less accurate (2.75 vs 0.32 cm)** and ~1 s slower
to settle than the specialist. It is also *less* accurate there than the PID with the same authority.
The table above shows why the nominal case is its weakest: with instant motors its error is 2.7 cm,
but with a realistic 20–30 ms lag (which it was trained on) it drops to 1.0 cm.

### Viewer
Trajectories: `results/trajectories/windy_{ppo_nominal,ppo_robust,pid_25}_seed0.npz`. To reproduce:

    python scripts/record.py --model "PPO nominal=models/hover_ppo.zip" \
        --robust-model "PPO robust=models/hover_robust_ppo.zip" --pid-robust \
        --mass 1.1 --wind 1.0 --seeds 0 --episode-len 15 --prefix windy
    python scripts/export_viewer.py results/trajectories/windy_ppo_nominal_seed0.npz \
        results/trajectories/windy_ppo_robust_seed0.npz results/trajectories/windy_pid_25_seed0.npz \
        --title "Mass 1.1x + 1.0 m/s² wind: nominal PPO vs robust PPO vs PID" --standalone

Seed 0 at mass 1.1× with 1.0 m/s² wind:

| Controller | Outcome | Settle time | Mean error |
|---|---|---|---|
| PPO nominal | crashes after 1.5 s | – | – |
| PPO robust | holds | 1.0 s | 2.7 cm |
| PID ±25% | holds | 5.7 s | 8.1 cm |

The viewer draws the wind as an arrow labelled with its strength and the mass scale. These come from
`meta["randomization"]`.

## Caveats

* **Single training seed for the robust policy and the ablation.** The ablation gap is large and consistent
  across cells, but the exact numbers would move with more seeds. The *nominal* PPO reference now has three
  training seeds ([figures/seeds_summary.md](figures/seeds_summary.md)): calm-air error 0.32 / 0.49 / 0.34 cm
  (0.38 ± 0.09) and settle 1.41–1.45 s, so its role as the precise-but-fragile baseline holds; its Phase 3 sweep
  rows are still seed 0 only. The smoothness-shaped successor was also re-run on three seeds (see
  [smoothness_notes.md](smoothness_notes.md)).
* **The robust policy is rough.** Its action smoothness is ~4 units per step (about 20% RPM per step), which is
  ~130× the nominal policy and 2.5× the ±25% PID.
  * Causes: the 5×-wider action unit weakens the smoothness penalty in RPM terms, and it learned
    from noisy observations.
  * Real motors would low-pass much of this. Still, before hardware it should get a stronger
    smoothness penalty, an action-rate penalty in RPM units, or a low-pass on the action.
  * Max tilt is 15.6° vs 9.4° for the nominal policy.
* **Light-drone weak spot.** At 0.8× mass the robust policy has its largest error (7.6–8 cm): a 4.5 cm
  altitude bias plus ~5 cm horizontal wobble.
  * Cause: the leaky integrator needs a residual error to hold its state, and the light drone effectively has higher loop gain.
  * Still within the training range, and better than the ablation (16 cm).
* **The comparison is not perfectly controlled.**
  * The integral is computed from the *true* position; observation noise is added afterwards.
  * PPO robust and the ±25% / full PIDs run at 48 Hz; the Phase 1 controllers run at 30 Hz.
  * Of the three PIDs, only the full-authority one avoids a reference governor.
* **Wind in the sweep is constant, with no gusts.** Gusts (σ = 0.2 m/s²) were only in training.
  Motor efficiency and sensor noise are not swept.
* **"Steady-state error" averages only non-crashed episodes,** so it flatters controllers that crash often.
* **Gust random stream changed.** The Phase 3 parameters draw from the same per-seed generator as the gust
  process. A Phase 1 config *with gusts* therefore sees a different gust sequence than before. Phase 1
  results had no gusts and reproduce exactly.
