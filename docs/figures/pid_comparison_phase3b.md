PPO vs. PID on `HoverEnv`: 20 seeds (same start positions), 15 s episodes, mean ± std over episodes.

| Controller | Settle time [s] | Steady-state mean error [cm] | RMS error [cm] | Max tilt [deg] | Crash rate | Action smoothness | Smoothness [% hover RPM] |
|---|---|---|---|---|---|---|---|
| PPO | 1.41 ± 0.14 | 0.32 ± 0.03 | 0.33 ± 0.04 | 9.4 ± 2.7 | 0% (0/20) | 0.032 ± 0.007 | 0.16 ± 0.03 |
| PID | 3.01 ± 0.37 | 1.76 ± 0.45 | 2.39 ± 1.11 | 5.2 ± 2.0 | 0% (0/20) | 0.920 ± 0.009 | 4.60 ± 0.05 |
| PID (full authority) | 0.94 ± 0.37 (19/20 settled) | 1.98 ± 0.24 | 2.16 ± 0.27 | 27.2 ± 11.1 | 5% (1/20) | 1.561 ± 0.028 | 7.80 ± 0.14 |
| PID, clipped, no setpoint limit | n/a (0/20 settled) | n/a | n/a | n/a | 100% (20/20) | n/a | n/a |
| PPO robust (±25% RPM, 48 Hz, integral obs) | 2.53 ± 0.93 | 2.75 ± 0.18 | 3.23 ± 0.32 | 15.6 ± 4.5 | 0% (0/20) | 4.071 ± 0.168 | 20.36 ± 0.84 |
| PPO smooth (robust + smoothness shaping) | 1.36 ± 0.59 | 0.75 ± 0.05 | 1.08 ± 0.13 | 13.5 ± 2.4 | 0% (0/20) | 0.021 ± 0.002 | 0.10 ± 0.01 |
| PID, clipped to ±25% RPM (48 Hz) | 2.94 ± 0.35 | 1.61 ± 0.38 | 2.14 ± 0.92 | 2.7 ± 0.5 | 0% (0/20) | 1.615 ± 0.055 | 8.08 ± 0.28 |

- *Settle time*: first time after which the drone stays within 10 cm of the target.
- *Steady-state error*: distance to target after the first 3 s (mean and RMS); error, tilt and smoothness are over episodes that did not crash.
- *Action smoothness*: mean |Δaction| per control step, in HoverEnv units (1 = 5% of hover RPM), so it is comparable across controllers (rows in RobustHoverEnv are converted: ×5, and they take 48 instead of 30 steps per second).
- *PID* is clipped to the RL agent's ±5% RPM band and uses a 0.1 m reference governor (setpoint moved towards the target at most 0.1 m ahead of the drone); the last row is the same clipped PID without it.
