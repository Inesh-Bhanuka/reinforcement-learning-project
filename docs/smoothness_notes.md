# Smoothness follow-up: a robust hover policy with smooth motor commands

Follow-up to [phase3_notes.md](phase3_notes.md). Code: `quadrl/envs/robust_env.py` (`SmoothWeights`,
`SMOOTH_PRESET`, `SmoothnessMixin`), `scripts/train_robust.py --smooth`, `scripts/eval_robust.py`,
`scripts/robustness.py --preset phase3b`, `scripts/compare_pid.py --smooth-model`, `scripts/plot_smoothness.py`.
Model: `models/hover_smooth_ppo.zip`.

## Problem

The Phase 3 robust policy never crashed in the sweep, but its motor commands chattered. On the calm
nominal hover it moved each motor by **20% of hover RPM per control step** on average (mean |Δcommand|),
nearly bang-bang inside its ±25% band. That is 130× the nominal policy and 2.5× the PID with the same
authority. It was also 2.75 cm off target, against 0.32 cm for the nominal policy.

Why: HoverEnv's smoothness term, `-0.02·‖a_t − a_{t−1}‖`, is written in *action* units. With 5× the action
scale it costs 5× less per RPM change. On top of that, the policy's exploration std had collapsed to 0.05,
so nothing in training ever pushed it out of the chattering solution.

## Design

### Reward terms in physical units
`RobustHoverEnv(smooth_weights=SmoothWeights(...))` adds these terms to the unchanged base reward each control
step, with `u_t = action_scale · a_t` = the command as a fraction of hover RPM:

| Term | Formula | `SMOOTH_PRESET` weight |
|---|---|---|
| action rate | `−w · ‖u_t − u_{t−1}‖₂` | 1.0 |
| jerk (2nd difference) | `−w · ‖u_t − 2u_{t−1} + u_{t−2}‖₂` | 0.5 |
| extra tilt | `−w · (\|roll\| + \|pitch\|)` [rad] (base already has 0.1) | 0.1 |
| extra body rate | `−w · ‖ω‖` [rad/s] (base already has 0.01) | 0.01 |
| precision bonus | `+w · exp(−dist / 3 cm)` | 0.5 |

* **Physical units.** A 1% RPM change costs the same at any `action_scale` (tested).
* **Calibration.** On the old robust policy the rate + jerk terms cost ≈0.35 per step in the randomised
  training distribution: rate −0.21, jerk −0.13. The distance reward is ≤1 per step. A policy that moves the
  motors by ~0.1–1% per step pays ≈0.01. Tilt and spin are only doubled, because tilt is needed to fight wind.
* **Why the precision bonus.** The base `exp(−2·dist)` is almost flat near the target: 0.947 at 2.75 cm against
  0.994 at 0.3 cm. The extra `0.5·exp(−dist/3 cm)` has a ~8× steeper gradient within a few cm, so the last
  centimetres matter to the policy.
* **Observability.** The terms only use u_t, u_{t−1} and u_{t−2}. These are already in the observation's
  0.5 s action buffer, so the reward is a function of observed history.
* **Interface unchanged.** The observation is unchanged (**111** entries) and the action is unchanged.
  `smooth_weights=None` is the default and leaves the reward bit-identical, so all Phase 3 models and
  sweeps reproduce (tested).
* **Curriculum.** `smooth_scale` multiplies all five terms. `train_robust.py` ramps it linearly from
  `--smooth-ramp-start` to 1 over `--smooth-ramp-frac` of training (default 0 → 1 over the first 25%,
  the same window as the randomisation curriculum). The early policy can therefore learn to fly before the
  penalties bite.

### Why not a low-pass action filter (evidence)
A filter is the other obvious fix. Before adding one to the env, I flew the *existing* robust policy through a
first-order filter on its output, `u ← u + α(a − u)` (`eval_robust.py --ema`). Results on 40 randomised and
10 nominal episodes:

| Robust policy + filter | DR crashes | DR error | Nominal error | Nominal smoothness |
|---|---|---|---|---|
| no filter | 1/40 | 3.2 cm | 2.7 cm | 20.3 % |
| EMA α = 0.5 (τ ≈ 21 ms) | 9/40 | 9.7 cm | 7.4 cm | 4.3 % |
| EMA α = 0.25 (τ ≈ 73 ms) | 30/40 | 17.4 cm | 22.3 cm | 1.1 % |

* A filter is extra phase lag in the loop. It stacks on the motor lag and delay that the policy must already
  tolerate (up to 50 ms + 17 ms in training).
* A policy trained *with* a filter would adapt, but the policy would then need the filter state.
  That state is not in the observation unless the buffer is reinterpreted.
* Penalising the rate leaves it to the policy to decide when it needs bandwidth.

So I kept the shaping and left the filter out of the env. `LowPass` lives only in `eval_robust.py` as an
evaluation tool.

## Training

All runs use 8 DummyVecEnv envs (1 CPU each), PPO 4096 samples per update, batch 512, 10 epochs, and the
`ROBUST_TRAIN_CONFIG` randomisation, with checkpoints every 250k steps. They ran in parallel on the 4-CPU machine.

| Run | Start | Steps | LR | Notes |
|---|---|---|---|---|
| **scratch** | new policy (`log_std_init −1`) | 4M | 3e-4 | DR curriculum 25%, shaping ramp 0→1 over 25% (same as Phase 3 + `--smooth`) |
| fine-tune | `hover_robust_ppo.zip` (policy + critic) | 2M | 1e-4 | no DR curriculum, shaping ramp 0.25→1 over 10% |
| fine-tune, std reset | same, with `--reset-log-std -1.6` (std 0.05 → 0.2) | 1.5M | 1e-4 | added once the plain fine-tune turned out to stay rough |

Commands:

    python scripts/train_robust.py --smooth --name hover_smooth_scratch_ppo --checkpoint-freq 250000
    python scripts/train_robust.py --smooth --init-model models/hover_robust_ppo.zip --timesteps 2000000 \
        --learning-rate 1e-4 --curriculum-frac 0 --smooth-ramp-start 0.25 --smooth-ramp-frac 0.1
    # + --reset-log-std -1.6 --timesteps 1500000 for the std-reset variant

### Checkpoint selection
I did not use EvalCallback's 10-episode `best_model`. `scripts/eval_robust.py` flies every candidate on the
same **80 randomised episodes** (full training distribution, seeds 10000–10079) plus 10 nominal ones, each 15 s.
Ranking: fewest DR crashes first, then the lowest `DR error + nominal error + DR smoothness`.

Scratch-run checkpoints:

| Checkpoint | DR crashes | DR error | DR smoothness | Nominal error | Nominal smoothness | Score |
|---|---|---|---|---|---|---|
| **3.75M (committed)** | 2/80 | 2.26 cm | 0.70 % | 0.75 cm | 0.10 % | **3.71** |
| 3.5M | 3/80 | 2.45 | 0.71 | 0.87 | 0.10 | 4.03 |
| 3.0M | 2/80 | 2.61 | 0.81 | 0.83 | 0.13 | 4.24 |
| 2.5M | 2/80 | 2.37 | 0.90 | 0.95 | 0.30 | 4.23 |
| EvalCallback best (2.6M) | 3/80 | 2.37 | 0.86 | 0.99 | 0.21 | 4.22 |
| final (4.0M) | **8/80** | 2.62 | 0.71 | 0.83 | 0.09 | 4.16 |

The final checkpoint would have been a bad pick: 8/80 crashes. The scores of neighbouring checkpoints move by
±1–3 crashes per 80 episodes, which is roughly the noise level of this test.

### Scratch vs fine-tune (same 80 + 10 episodes)

| Policy | DR crashes | DR error | DR smoothness | Nominal error | Nominal smoothness | Nominal settle |
|---|---|---|---|---|---|---|
| PPO robust (Phase 3) | 2/80 | 3.04 cm | 9.53 % | 2.74 cm | 20.3 % | 2.27 s |
| fine-tune, 2M | 2/80 | 2.31 | 7.55 | 0.75 | 8.78 | 1.82 |
| fine-tune + std reset, 1M | 2/80 | 2.01 | 4.70 | 0.70 | 5.91 | 0.77 |
| fine-tune + std reset, 1.5M | 6/80 | 1.89 | 3.10 | 0.56 | 4.04 | 0.74 |
| **from scratch, 3.75M** | 2/80 | 2.26 | **0.70** | 0.75 | **0.10** | 1.28 |

* **Fine-tuning fixes precision but not smoothness.** It recovers calm-air accuracy quickly: 2.74 → 0.75 cm
  within 2M steps, mostly from the precision bonus. Smoothness only goes from 20% to ~9%. With std 0.05 the
  policy keeps exploring around its bang-bang solution.
* **Resetting the std helps, but not enough.** It reaches 4% smoothness and the best precision (0.56 cm), but at
  1.5M steps it already crashes more (6/80).
* **From scratch is 10–90× smoother** at the same precision. A policy that learns to fly under the penalty never
  enters the chattering regime. It costs 4M steps (~70 min) against 2M (~30 min) for the fine-tune.

## Results

### Calm nominal hover (`compare_pid.py --robust-model … --smooth-model …`, 20 seeds, 15 s)
Full table: [figures/pid_comparison_phase3b.md](figures/pid_comparison_phase3b.md).

| Controller | Settle time | Mean error | Max tilt | Crashes | Smoothness [% hover RPM / step] |
|---|---|---|---|---|---|
| PPO nominal (±5%, 30 Hz) | 1.41 ± 0.14 s | **0.32 ± 0.03 cm** | **9.4°** | 0/20 | 0.16 |
| PPO robust (±25%, 48 Hz) | 2.53 ± 0.93 s | 2.75 ± 0.18 cm | 15.6° | 0/20 | 20.36 |
| **PPO smooth** (±25%, 48 Hz) | **1.36 ± 0.59 s** | 0.75 ± 0.05 cm | 13.5° | 0/20 | **0.10** |
| PID ±25% (48 Hz) | 2.94 ± 0.35 s | 1.61 ± 0.38 cm | 2.7° | 0/20 | 8.08 |

* The smooth policy settles as fast as the nominal specialist.
* It is 3.7× more accurate than the robust policy and 2× more accurate than the same-authority PID.
* Its commands are 200× smoother than the robust policy's. Per step they are slightly smoother than the nominal
  policy's, and per second they are about the same.
* It is still 2.3× less precise than the nominal specialist (0.75 vs 0.32 cm).

![smoothness comparison](figures/smoothness_comparison.png)

### Mass × wind grid (`robustness.py --preset phase3b`, 28 cells × 10 seeds, nominal motors)
Full tables: [figures/robustness_phase3b.md](figures/robustness_phase3b.md); figure `figures/robustness_phase3b.png`.

| Controller | Crash rate | Cells with no crash | Mean error over cells | Worst cell | Smoothness [% hover RPM / step] |
|---|---|---|---|---|---|
| PPO nominal | 60.7% | 8 / 28 | 16.6 cm* | 33.1 cm* | 0.45* |
| PPO robust | 0% | 28 / 28 | 4.1 cm | 8.0 cm | 19.26 |
| **PPO smooth** | **0%** | **28 / 28** | **1.6 cm** | **2.9 cm** | **0.10** |
| PID ±25% | 0% | 28 / 28 | 6.1 cm | 21.2 cm | 8.33 |
| PID full | 2.5% | 24 / 28 | 3.4 cm* | 5.7 cm* | 8.28 |

\* averaged over episodes that did not crash only.

* **Robustness is kept and accuracy improves everywhere.** Mean error over the grid falls from 4.1 to 1.6 cm.
* **The light-drone weak spot is mostly gone.** At 0.8× mass the error is 1.8–2.9 cm, against 7.6–8.0 cm for
  the robust policy.
* **Wind costs a little more.** At nominal mass the error is 0.8 / 1.0 / 1.5 / 2.1 cm at 0 / 0.5 / 1 / 1.5 m/s²,
  against 2.7 → 3.7 cm for the robust policy. The smoother policy leans more on the slow integral, so its
  error grows a bit more with wind, but it stays well below the robust policy's.

### Motor dynamics (nominal mass, no wind): crash rate / error / smoothness

| Controller | τ 0 | 20 | 50 ms | delay 0 | 17 | 33 ms |
|---|---|---|---|---|---|---|
| PPO nominal | 0% / 0.3 / 0.17 | 0% / 1.6 / 1.47 | 100% | 0% / 0.3 / 0.17 | 0% / 1.8 / 1.56 | 100% |
| PPO robust | 0% / 2.7 / 20.3 | 0% / 1.0 / 10.2 | 0% / 1.1 / 9.8 | 0% / 2.7 / 20.3 | 0% / 1.1 / 10.4 | 0% / 1.4 / 9.9 |
| **PPO smooth** | 0% / 0.8 / 0.10 | 0% / 0.7 / 0.11 | **0% / 0.7 / 0.14** | 0% / 0.8 / 0.10 | 0% / 0.7 / 0.13 | **0% / 0.7 / 1.11** |
| PID ±25% | 0% / 1.6 / 8.1 | 0% / 1.5 / 4.9 | 0% / 1.5 / 3.0 | 0% / 1.6 / 8.1 | 0% / 1.6 / 4.7 | 0% / 1.9 / 3.1 |
| PID full | 0% / 1.5 / 8.1 | 20% / 1.1 / 4.9 | 100% | 0% / 1.5 / 8.1 | 0% / 1.4 / 4.8 | 90% / 1.4 / 3.2 |

(errors in cm, smoothness in % hover RPM per step; all points in [figures/robustness_phase3b.md](figures/robustness_phase3b.md)
and `figures/robustness_phase3b_motor.png`)

* **No crashes anywhere in the motor sweep.** Error stays at 0.7–0.8 cm throughout.
* **The 33 ms delay is the first sign of a limit.** It is twice the training maximum, and smoothness rises from
  0.13% to 1.1% per step: the loop starts to ring, though it is still 10× smoother than the robust policy there.

### Multi-seed check (training seeds 0, 1, 2)

Two more from-scratch runs (`train_robust.py --smooth --seed {1,2} --checkpoint-freq 250000`, full 4M steps, same
settings) were selected exactly like seed 0: every checkpoint from 2.0M to 4.0M plus EvalCallback's best on the same
80 randomised + 10 nominal episodes, ranked by DR crashes then score. Picks: seed 1 at 2.25M, seed 2 at 4.0M
(`models/hover_smooth_ppo_s{1,2}.zip`). The grid uses the same 28 cells × 10 seeds plus the motor sweep; the
nominal rows the same 20 `compare_pid.py` seeds. Full tables: [figures/seeds_summary.md](figures/seeds_summary.md).

| Training seed | DR crashes (80) | Grid crashes | Grid mean error | Worst cell | Grid smoothness | Calm-air error | Settle | Calm-air smoothness |
|---|---|---|---|---|---|---|---|---|
| 0 (committed, 3.75M) | 2 | 0% | 1.58 cm | 2.87 cm | 0.10 % | 0.75 cm | 1.36 s | 0.10 % |
| 1 (2.25M) | 3 | 0% | 1.48 | 2.70 | 0.16 | 0.60 | 1.52 | 0.31 |
| 2 (4.0M) | 1 | 0% | 1.92 | 3.52 | 0.23 | 0.76 | 1.02 | 0.56 |
| **mean ± std** | 2.0 ± 1.0 | **0%** | **1.66 ± 0.23** | 3.03 ± 0.43 | 0.16 ± 0.06 | 0.70 ± 0.09 | 1.30 ± 0.26 | 0.32 ± 0.23 |
| PPO robust (1 seed) | 2 | 0% | 4.12 | 8.02 | 19.3 | 2.75 | 2.53 | 20.4 |
| PID ±25% | – | 0% | 6.09 | 21.2 | 8.3 | 1.61 | 2.94 | 8.1 |

* **Robustness and accuracy hold for every seed.** No seed crashes anywhere in the grid or the motor sweep
  (0–50 ms lag, 0–33 ms delay), and every seed's grid error (1.5–1.9 cm) is less than half the robust policy's
  (4.1 cm). Calm-air error is 0.60–0.76 cm: 3.6–4.6× better than the robust policy and 2.1–2.7× better than the
  ±25% PID.
* **The smoothness factor is seed-dependent.** Seed 0 is the smoothest of the three. On the calm hover the
  three seeds move the motors by 0.10 / 0.31 / 0.56% per step, so they are **36–200× smoother than the robust
  policy** (seed 0 alone: 200×) and 14–80× smoother than the ±25% PID. All three are still smoother than
  every fine-tuned variant (≥ 4%), so "from scratch beats fine-tuning on smoothness" holds, at **7–90×** rather
  than 10–90×.
* **Late checkpoints are not reliably better.** Seed 1's best checkpoint is at 2.25M; seed 2's final (4.0M) one
  won. The crash count per 80 episodes moves by up to 3 between neighbouring checkpoints, so checkpoint
  selection on a large evaluation set remains necessary.
* **The light-drone and wind trends repeat.** At 0.8× mass the error is 1.2–3.5 cm across seeds; at nominal mass
  it grows from 0.6–0.8 cm (no wind) to 2.1–2.5 cm at 1.5 m/s².

![hover over seeds](figures/hover_seeds_summary.png)

## Recommendation for the next phase (gate racing)

Start from **`models/hover_smooth_ppo.zip`**.

* **Env and interface.** `RobustHoverEnv` (or `RobustWaypointEnv`): ±25% RPM, 48 Hz, observation shape
  **(1, 111)** = 12 kinematic + 24×4 action buffer + 3 error integral. The action is (1, 4) in [-1, 1].
* **Why this one.**
  * It is the only robust policy whose commands are plausible for real motors.
  * It has the lowest error of all robust controllers.
  * Its interface is identical to `hover_robust_ppo.zip`, so it is a drop-in replacement.
* **Keep the shaping on (`smooth_weights=SMOOTH_PRESET`) when fine-tuning for gates.** If it is turned off, the
  policy is free to drift back to chattering, the way the fine-tune experiment showed it stays there.
  The precision term and the extra tilt penalty may need lowering for aggressive racing.

## Caveats

* **Three training seeds for the from-scratch policy, one for the others.** The scratch policy's numbers above
  now come with their seed spread (multi-seed check). The fine-tune variants and the Phase 3 robust policy are
  still single runs. Differences of ±0.3 cm or a few crashes per 80 episodes are within seed noise.
* **Crashes in the training distribution are not zero.** 2/80 episodes crashed (2.5%), the same as the Phase 3
  robust policy on these seeds (2/80).
  * Every crash over all candidates is in the compound worst corner: 17 ms delay plus 30–50 ms lag,
    usually with a 0.8–1.2× mass, and mostly during the first 1–2 s of take-off.
  * The sweep varies lag and delay one at a time, which is why it shows 0%.
* **Checkpoint choice is a mild selection effect.** The checkpoint was picked on the same 80 episodes reported
  in the selection table. The sweep and the nominal comparison use different seeds and conditions, and those
  are the headline numbers.
* **Max tilt is still 13.5°** on the nominal hover (nominal policy: 9.4°, PID ±25%: 2.7°). The metric is the
  episode maximum, so it reflects the fast approach from the start position: the smooth policy settles in
  1.36 s, against 2.9 s for the PID. Steady hover is level, but I did not separate the two phases.
* **Smoothness is per control step,** so 30 Hz controllers (PPO nominal) take bigger steps for the same physical
  slew rate than 48 Hz ones. Per second, the smooth policy and the nominal one are about equal:
  0.10 × 48 ≈ 0.16 × 30 ≈ 5% hover RPM/s.
* **Some other conditions are untested here.** As in Phase 3, the sweep wind is constant with no gusts, and
  the integral uses the true position. Sensor noise and motor spread were only in training.
* **Correction to phase3_notes.md.** It lists "14 / 28" crash-free cells for PPO nominal; the re-run
  (identical crash grid) gives 8 / 28. The other Phase 3 numbers (61% crashes, 16.6 / 4.1 / 6.1 / 3.4 cm) reproduce exactly.
