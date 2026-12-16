Phase 3 robustness sweep: 10 seeds per cell, 15 s episodes, same seeds (start positions, wind headings) for every controller. Wind is a constant horizontal force (0.5 m/s² ≙ 0.0135 N on the 27 g Crazyflie) in a random direction per seed, no gusts; the controllers are not told the true mass or wind. Motor dynamics are nominal (instant, no delay) in the mass × wind grid.

Controllers: *PPO nominal* = Phase 1 policy (HoverEnv, ±5% RPM, 30 Hz); *PPO robust* = domain-randomised policy (RobustHoverEnv, ±25% RPM, 48 Hz, error-integral observation); *PPO robust, no integral* = ablation, same training without the integral observation; *PID ±5%* = Phase 1 clipped PID (30 Hz); *PID ±25%* = the same PID clipped to the robust env's authority (48 Hz); *PID full* = PID with the motors' full 0–MAX_RPM range (48 Hz). Both clipped PIDs use the 0.1 m reference governor. *PPO smooth* = the robust setup trained from scratch with action-rate, jerk, attitude and precision reward terms (docs/smoothness_notes.md). Smoothness = mean |Δcommand| per control step in % of hover RPM (episodes that did not crash); note PPO nominal steps at 30 Hz, the others at 48 Hz.

### Summary over the mass × wind grid

| Controller | Crash rate | Cells with no crash | Mean error over cells [cm] | Worst cell [cm] | Smoothness [% hover RPM / step] |
|---|---|---|---|---|---|
| PPO nominal | 60.7% | 8 / 28 | 16.6* | 33.1* | 0.45 |
| PPO robust | 0.0% | 28 / 28 | 4.1 | 8.0 | 19.26 |
| PPO smooth | 0.0% | 28 / 28 | 1.6 | 2.9 | 0.10 |
| PID ±25% | 0.0% | 28 / 28 | 6.1 | 21.2 | 8.33 |
| PID full | 2.5% | 24 / 28 | 3.4* | 5.7* | 8.28 |

\* averaged over episodes that did not crash only.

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

**PPO smooth**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 0% | 0% | 0% | 0% |
| 0.9× | 0% | 0% | 0% | 0% |
| 0.95× | 0% | 0% | 0% | 0% |
| 1× | 0% | 0% | 0% | 0% |
| 1.05× | 0% | 0% | 0% | 0% |
| 1.1× | 0% | 0% | 0% | 0% |
| 1.2× | 0% | 0% | 0% | 0% |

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

**PPO smooth**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 1.8 | 1.9 | 2.3 | 2.9 |
| 0.9× | 0.6 | 1.0 | 1.6 | 2.3 |
| 0.95× | 0.7 | 1.0 | 1.6 | 2.2 |
| 1× | 0.8 | 1.0 | 1.5 | 2.1 |
| 1.05× | 0.8 | 1.0 | 1.5 | 2.1 |
| 1.1× | 0.8 | 1.1 | 1.6 | 2.1 |
| 1.2× | 1.6 | 1.7 | 2.1 | 2.6 |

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

### Action smoothness: mean |Δcommand| per control step [% hover RPM]

**PPO nominal**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | – | – | – | – |
| 0.9× | – | – | – | 0.66 |
| 0.95× | 1.15 | 1.14 | 1.02 | 0.98 |
| 1× | 0.17 | 0.16 | 0.16 | 0.22 |
| 1.05× | 0.23 | 0.19 | 0.19 | 0.10 |
| 1.1× | 0.01 | – | – | – |
| 1.2× | – | – | – | – |

**PPO robust**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 16.86 | 16.87 | 17.16 | 17.04 |
| 0.9× | 19.28 | 19.35 | 19.39 | 19.56 |
| 0.95× | 19.99 | 20.14 | 20.29 | 20.44 |
| 1× | 20.25 | 20.39 | 20.62 | 20.82 |
| 1.05× | 20.42 | 20.64 | 20.81 | 20.91 |
| 1.1× | 19.95 | 20.03 | 19.98 | 19.89 |
| 1.2× | 17.02 | 17.20 | 17.02 | 16.88 |

**PPO smooth**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 0.10 | 0.10 | 0.10 | 0.11 |
| 0.9× | 0.10 | 0.10 | 0.10 | 0.11 |
| 0.95× | 0.10 | 0.10 | 0.11 | 0.12 |
| 1× | 0.10 | 0.10 | 0.11 | 0.12 |
| 1.05× | 0.10 | 0.10 | 0.11 | 0.12 |
| 1.1× | 0.10 | 0.10 | 0.10 | 0.12 |
| 1.2× | 0.08 | 0.08 | 0.09 | 0.10 |

**PID ±25%**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 7.99 | 8.57 | 8.25 | 7.96 |
| 0.9× | 8.05 | 8.55 | 8.42 | 8.23 |
| 0.95× | 8.00 | 8.61 | 8.48 | 8.34 |
| 1× | 8.09 | 8.62 | 8.51 | 8.35 |
| 1.05× | 8.10 | 8.60 | 8.46 | 8.29 |
| 1.1× | 8.11 | 8.61 | 8.54 | 8.34 |
| 1.2× | 8.15 | 8.29 | 8.39 | 8.36 |

**PID full**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 8.13 | 8.57 | 8.24 | 7.84 |
| 0.9× | 8.03 | 8.41 | 8.34 | 8.04 |
| 0.95× | 8.05 | 8.55 | 8.57 | 8.26 |
| 1× | 8.06 | 8.57 | 8.52 | 8.08 |
| 1.05× | 7.98 | 8.51 | 8.48 | 8.30 |
| 1.1× | 7.95 | 8.44 | 8.49 | 8.31 |
| 1.2× | 7.94 | 8.52 | 8.47 | 8.33 |

### Motor lag: first-order time constant τ (nominal mass, no wind)

Each cell: crash rate / steady-state mean error / smoothness.

| Controller | τ = 0 ms | τ = 10 ms | τ = 20 ms | τ = 30 ms | τ = 50 ms |
|---|---|---|---|---|---|
| PPO nominal | 0% / 0.3 cm / 0.17% | 0% / 0.3 cm / 0.79% | 0% / 1.6 cm / 1.47% | 40% / 2.7 cm / 1.36% | 100% / – / – |
| PPO robust | 0% / 2.7 cm / 20.25% | 0% / 1.4 cm / 13.73% | 0% / 1.0 cm / 10.16% | 0% / 1.0 cm / 9.92% | 0% / 1.1 cm / 9.75% |
| PPO smooth | 0% / 0.8 cm / 0.10% | 0% / 0.7 cm / 0.11% | 0% / 0.7 cm / 0.11% | 0% / 0.7 cm / 0.11% | 0% / 0.7 cm / 0.14% |
| PID ±25% | 0% / 1.6 cm / 8.09% | 0% / 1.5 cm / 6.09% | 0% / 1.5 cm / 4.92% | 0% / 1.5 cm / 4.23% | 0% / 1.5 cm / 2.98% |
| PID full | 0% / 1.5 cm / 8.06% | 0% / 1.3 cm / 6.13% | 20% / 1.1 cm / 4.93% | 90% / 1.0 cm / 4.12% | 100% / – / – |

### Motor delay: pure delay in physics steps of 4.2 ms (nominal mass, no wind)

Each cell: crash rate / steady-state mean error / smoothness.

| Controller | 0 (0 ms) | 1 (4 ms) | 2 (8 ms) | 4 (17 ms) | 8 (33 ms) |
|---|---|---|---|---|---|
| PPO nominal | 0% / 0.3 cm / 0.17% | 0% / 0.3 cm / 0.50% | 0% / 0.4 cm / 0.89% | 0% / 1.8 cm / 1.56% | 100% / – / – |
| PPO robust | 0% / 2.7 cm / 20.25% | 0% / 1.8 cm / 16.92% | 0% / 1.0 cm / 10.61% | 0% / 1.1 cm / 10.43% | 0% / 1.4 cm / 9.93% |
| PPO smooth | 0% / 0.8 cm / 0.10% | 0% / 0.8 cm / 0.10% | 0% / 0.7 cm / 0.11% | 0% / 0.7 cm / 0.13% | 0% / 0.7 cm / 1.11% |
| PID ±25% | 0% / 1.6 cm / 8.09% | 0% / 1.5 cm / 7.06% | 0% / 1.7 cm / 6.04% | 0% / 1.6 cm / 4.74% | 0% / 1.9 cm / 3.12% |
| PID full | 0% / 1.5 cm / 8.06% | 0% / 1.3 cm / 7.04% | 0% / 1.4 cm / 5.98% | 0% / 1.4 cm / 4.80% | 90% / 1.4 cm / 3.20% |

Thrust headroom: ±5% RPM is 0.90–1.10× hover thrust, so the Phase 1 controllers cannot hold altitude beyond about ±10% mass; ±25% RPM is 0.56–1.56× hover thrust.
