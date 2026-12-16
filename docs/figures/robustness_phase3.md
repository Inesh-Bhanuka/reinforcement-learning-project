Phase 3 robustness sweep: 10 seeds per cell, 15 s episodes, same seeds (start positions, wind headings) for every controller. Wind is a constant horizontal force (0.5 m/s² ≙ 0.0135 N on the 27 g Crazyflie) in a random direction per seed, no gusts; the controllers are not told the true mass or wind. Motor dynamics are nominal (instant, no delay) in the mass × wind grid.

Controllers: *PPO nominal* = Phase 1 policy (HoverEnv, ±5% RPM, 30 Hz); *PPO robust* = domain-randomised policy (RobustHoverEnv, ±25% RPM, 48 Hz, error-integral observation); *PPO robust, no integral* = ablation, same training without the integral observation; *PID ±5%* = Phase 1 clipped PID (30 Hz); *PID ±25%* = the same PID clipped to the robust env's authority (48 Hz); *PID full* = PID with the motors' full 0–MAX_RPM range (48 Hz). Both clipped PIDs use the 0.1 m reference governor.

### Crash rate

**PPO nominal**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 100% | 100% | 100% | 100% |
| 0.9× | 100% | 100% | 100% | 90% |
| 0.95× | 0% | 0% | 0% | 0% |
| 1× | 0% | 0% | 0% | 10% |
| 1.05× | 0% | 20% | 20% | 70% |
| 1.1× | 90% | 100% | 100% | 100% |
| 1.2× | 100% | 100% | 100% | 100% |

**PPO robust**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 0% | 0% | 0% | 0% |
| 0.9× | 0% | 0% | 0% | 0% |
| 0.95× | 0% | 0% | 0% | 0% |
| 1× | 0% | 0% | 0% | 0% |
| 1.05× | 0% | 0% | 0% | 0% |
| 1.1× | 0% | 0% | 0% | 0% |
| 1.2× | 0% | 0% | 0% | 0% |

**PPO robust, no integral**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 0% | 0% | 0% | 0% |
| 0.9× | 0% | 0% | 0% | 0% |
| 0.95× | 0% | 0% | 0% | 0% |
| 1× | 0% | 0% | 0% | 0% |
| 1.05× | 0% | 0% | 0% | 0% |
| 1.1× | 0% | 0% | 0% | 0% |
| 1.2× | 0% | 0% | 0% | 0% |

**PID ±5%**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 100% | 100% | 100% | 100% |
| 0.9× | 100% | 100% | 100% | 100% |
| 0.95× | 80% | 70% | 70% | 0% |
| 1× | 0% | 0% | 0% | 0% |
| 1.05× | 100% | 90% | 100% | 100% |
| 1.1× | 100% | 100% | 100% | 100% |
| 1.2× | 100% | 100% | 100% | 100% |

**PID ±25%**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 0% | 0% | 0% | 0% |
| 0.9× | 0% | 0% | 0% | 0% |
| 0.95× | 0% | 0% | 0% | 0% |
| 1× | 0% | 0% | 0% | 0% |
| 1.05× | 0% | 0% | 0% | 0% |
| 1.1× | 0% | 0% | 0% | 0% |
| 1.2× | 0% | 0% | 0% | 0% |

**PID full**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 10% | 20% | 20% | 20% |
| 0.9× | 0% | 0% | 0% | 0% |
| 0.95× | 0% | 0% | 0% | 0% |
| 1× | 0% | 0% | 0% | 0% |
| 1.05× | 0% | 0% | 0% | 0% |
| 1.1× | 0% | 0% | 0% | 0% |
| 1.2× | 0% | 0% | 0% | 0% |

### Steady-state mean error [cm] (episodes that did not crash; – = all crashed)

**PPO nominal**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | – | – | – | – |
| 0.9× | – | – | – | 33.1 |
| 0.95× | 8.6 | 11.1 | 17.1 | 24.6 |
| 1× | 0.3 | 8.0 | 15.9 | 23.9 |
| 1.05× | 5.9 | 9.5 | 16.5 | 25.5 |
| 1.1× | 31.8 | – | – | – |
| 1.2× | – | – | – | – |

**PPO robust**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 7.6 | 7.8 | 8.0 | 8.0 |
| 0.9× | 4.3 | 4.2 | 4.5 | 5.1 |
| 0.95× | 3.5 | 3.6 | 3.9 | 4.4 |
| 1× | 2.7 | 2.8 | 3.1 | 3.7 |
| 1.05× | 2.4 | 2.5 | 2.9 | 3.5 |
| 1.1× | 2.4 | 2.5 | 2.9 | 3.6 |
| 1.2× | 3.3 | 3.7 | 4.0 | 4.4 |

**PPO robust, no integral**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 16.1 | 16.0 | 17.0 | 18.5 |
| 0.9× | 10.8 | 10.7 | 11.3 | 12.9 |
| 0.95× | 7.9 | 8.0 | 9.0 | 11.0 |
| 1× | 4.6 | 4.8 | 6.3 | 9.0 |
| 1.05× | 2.3 | 3.2 | 5.7 | 8.2 |
| 1.1× | 4.3 | 5.5 | 7.5 | 10.2 |
| 1.2× | 8.8 | 10.1 | 12.6 | 15.6 |

**PID ±5%**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | – | – | – | – |
| 0.9× | – | – | – | – |
| 0.95× | 3.3 | 3.6 | 5.0 | 8.4 |
| 1× | 1.7 | 2.4 | 4.8 | 11.7 |
| 1.05× | – | 3.8 | – | – |
| 1.1× | – | – | – | – |
| 1.2× | – | – | – | – |

**PID ±25%**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 4.2 | 4.6 | 5.7 | 9.8 |
| 0.9× | 2.6 | 3.1 | 4.5 | 8.5 |
| 0.95× | 2.0 | 2.6 | 4.3 | 8.7 |
| 1× | 1.6 | 2.3 | 4.4 | 9.6 |
| 1.05× | 1.8 | 2.6 | 4.8 | 10.6 |
| 1.1× | 2.8 | 3.6 | 6.3 | 13.2 |
| 1.2× | 6.5 | 7.4 | 11.1 | 21.2 |

**PID full**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 4.2 | 4.4 | 5.0 | 5.7 |
| 0.9× | 2.6 | 2.8 | 3.6 | 4.5 |
| 0.95× | 1.9 | 2.3 | 3.2 | 4.2 |
| 1× | 1.5 | 1.9 | 2.9 | 3.9 |
| 1.05× | 1.5 | 1.9 | 2.9 | 3.9 |
| 1.1× | 2.1 | 2.4 | 3.2 | 4.3 |
| 1.2× | 3.9 | 4.1 | 4.7 | 5.5 |

### Motor lag: first-order time constant τ (nominal mass, no wind)

Each cell: crash rate / steady-state mean error.

| Controller | τ = 0 ms | τ = 10 ms | τ = 20 ms | τ = 30 ms | τ = 50 ms |
|---|---|---|---|---|---|
| PPO nominal | 0% / 0.3 cm | 0% / 0.3 cm | 0% / 1.6 cm | 40% / 2.7 cm | 100% / – |
| PPO robust | 0% / 2.7 cm | 0% / 1.4 cm | 0% / 1.0 cm | 0% / 1.0 cm | 0% / 1.1 cm |
| PPO robust, no integral | 0% / 4.6 cm | 0% / 3.8 cm | 0% / 3.0 cm | 0% / 2.4 cm | 0% / 2.5 cm |
| PID ±5% | 0% / 1.7 cm | 0% / 1.8 cm | 50% / 2.1 cm | 100% / – | 100% / – |
| PID ±25% | 0% / 1.6 cm | 0% / 1.5 cm | 0% / 1.5 cm | 0% / 1.5 cm | 0% / 1.5 cm |
| PID full | 0% / 1.5 cm | 0% / 1.3 cm | 20% / 1.1 cm | 90% / 1.0 cm | 100% / – |

### Motor delay: pure delay in physics steps of 4.2 ms (nominal mass, no wind)

Each cell: crash rate / steady-state mean error.

| Controller | 0 (0 ms) | 1 (4 ms) | 2 (8 ms) | 4 (17 ms) | 8 (33 ms) |
|---|---|---|---|---|---|
| PPO nominal | 0% / 0.3 cm | 0% / 0.3 cm | 0% / 0.4 cm | 0% / 1.8 cm | 100% / – |
| PPO robust | 0% / 2.7 cm | 0% / 1.8 cm | 0% / 1.0 cm | 0% / 1.1 cm | 0% / 1.4 cm |
| PPO robust, no integral | 0% / 4.6 cm | 0% / 4.4 cm | 0% / 4.0 cm | 0% / 2.7 cm | 0% / 3.8 cm |
| PID ±5% | 0% / 1.7 cm | 0% / 1.8 cm | 0% / 1.9 cm | 60% / 2.0 cm | 100% / – |
| PID ±25% | 0% / 1.6 cm | 0% / 1.5 cm | 0% / 1.7 cm | 0% / 1.6 cm | 0% / 1.9 cm |
| PID full | 0% / 1.5 cm | 0% / 1.3 cm | 0% / 1.4 cm | 0% / 1.4 cm | 90% / 1.4 cm |

Thrust headroom: ±5% RPM is 0.90–1.10× hover thrust, so the Phase 1 controllers cannot hold altitude beyond about ±10% mass; ±25% RPM is 0.56–1.56× hover thrust.

### Nominal hover (no perturbation): what robustness costs

`scripts/compare_pid.py --seeds 20 --robust-model models/hover_robust_ppo.zip`: 20 seeds, 15 s, mean ± std. The first four rows are the Phase 1 table (HoverEnv, 30 Hz).

| Controller | Settle time [s] | Steady-state mean error [cm] | RMS error [cm] | Max tilt [deg] | Crash rate | Action smoothness |
|---|---|---|---|---|---|---|
| PPO | 1.41 ± 0.14 | 0.32 ± 0.03 | 0.33 ± 0.04 | 9.4 ± 2.7 | 0% (0/20) | 0.032 ± 0.007 |
| PID | 3.01 ± 0.37 | 1.76 ± 0.45 | 2.39 ± 1.11 | 5.2 ± 2.0 | 0% (0/20) | 0.920 ± 0.009 |
| PID (full authority) | 0.94 ± 0.37 (19/20 settled) | 1.98 ± 0.24 | 2.16 ± 0.27 | 27.2 ± 11.1 | 5% (1/20) | 1.561 ± 0.028 |
| PID, clipped, no setpoint limit | n/a (0/20 settled) | n/a | n/a | n/a | 100% (20/20) | n/a |
| PPO robust (±25% RPM, 48 Hz, integral obs) | 2.53 ± 0.93 | 2.75 ± 0.18 | 3.23 ± 0.32 | 15.6 ± 4.5 | 0% (0/20) | 4.071 ± 0.168 |
| PID, clipped to ±25% RPM (48 Hz) | 2.94 ± 0.35 | 1.61 ± 0.38 | 2.14 ± 0.92 | 2.7 ± 0.5 | 0% (0/20) | 1.615 ± 0.055 |

- *Settle time*: first time after which the drone stays within 10 cm of the target.
- *Steady-state error*: distance to target after the first 3 s (mean and RMS); error, tilt and smoothness are over episodes that did not crash.
- *Action smoothness*: mean |Δaction| per control step, in HoverEnv units (1 = 5% of hover RPM), so it is comparable across controllers (rows in RobustHoverEnv are converted: ×5, and they take 48 instead of 30 steps per second).
- *PID* is clipped to the RL agent's ±5% RPM band and uses a 0.1 m reference governor (setpoint moved towards the target at most 0.1 m ahead of the drone); the last row is the same clipped PID without it.
