PPO vs. PID on `HoverEnv`: 20 seeds (same start positions), 15 s episodes, mean ± std over episodes.

| Controller | Settle time [s] | Steady-state mean error [cm] | RMS error [cm] | Max tilt [deg] | Crash rate | Action smoothness |
|---|---|---|---|---|---|---|
| PPO | 1.41 ± 0.14 | 0.32 ± 0.03 | 0.33 ± 0.04 | 9.4 ± 2.7 | 0% (0/20) | 0.032 ± 0.007 |
| PID | 3.01 ± 0.37 | 1.76 ± 0.45 | 2.39 ± 1.11 | 5.2 ± 2.0 | 0% (0/20) | 0.920 ± 0.009 |
| PID (full authority) | 0.96 ± 0.41 (19/20 settled) | 1.95 ± 0.32 | 2.13 ± 0.34 | 27.2 ± 11.1 | 5% (1/20) | 1.567 ± 0.029 |
| PID, clipped, no setpoint limit | n/a (0/20 settled) | n/a | n/a | n/a | 100% (20/20) | n/a |

- *Settle time*: first time after which the drone stays within 10 cm of the target.
- *Steady-state error*: distance to target after the first 3 s (mean and RMS); error, tilt and smoothness are over episodes that did not crash.
- *Action smoothness*: mean |Δaction| per control step, in HoverEnv units (1 = 5% of hover RPM), so it is comparable across controllers.
- *PID* is clipped to the RL agent's ±5% RPM band and uses a 0.1 m reference governor (setpoint moved towards the target at most 0.1 m ahead of the drone); the last row is the same clipped PID without it.
