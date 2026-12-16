Robustness of hover control to model mismatch: 10 seeds per cell, 15 s episodes. Wind is a constant horizontal force (0.5 m/s² ≙ 0.0135 N on the 27 g Crazyflie) in a random direction per seed; the controllers are not told the true mass.

### Crash rate

**PPO**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 100% | 100% | 100% | 100% |
| 0.9× | 100% | 100% | 100% | 90% |
| 0.95× | 0% | 0% | 0% | 0% |
| 1× | 0% | 0% | 0% | 10% |
| 1.05× | 0% | 20% | 20% | 70% |
| 1.1× | 90% | 100% | 100% | 100% |
| 1.2× | 100% | 100% | 100% | 100% |

**PID**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 100% | 100% | 100% | 100% |
| 0.9× | 100% | 100% | 100% | 100% |
| 0.95× | 80% | 70% | 70% | 0% |
| 1× | 0% | 0% | 0% | 0% |
| 1.05× | 100% | 90% | 100% | 100% |
| 1.1× | 100% | 100% | 100% | 100% |
| 1.2× | 100% | 100% | 100% | 100% |

**PID (full authority)**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 30% | 50% | 40% | 50% |
| 0.9× | 10% | 20% | 20% | 20% |
| 0.95× | 0% | 10% | 10% | 0% |
| 1× | 0% | 0% | 0% | 0% |
| 1.05× | 0% | 0% | 0% | 0% |
| 1.1× | 0% | 0% | 0% | 0% |
| 1.2× | 0% | 0% | 0% | 0% |

### Steady-state mean error [cm] (episodes that did not crash; – = all crashed)

**PPO**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | – | – | – | – |
| 0.9× | – | – | – | 33.1 |
| 0.95× | 8.6 | 11.1 | 17.1 | 24.6 |
| 1× | 0.3 | 8.0 | 15.9 | 23.9 |
| 1.05× | 5.9 | 9.5 | 16.5 | 25.5 |
| 1.1× | 31.8 | – | – | – |
| 1.2× | – | – | – | – |

**PID**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | – | – | – | – |
| 0.9× | – | – | – | – |
| 0.95× | 3.3 | 3.6 | 5.0 | 8.4 |
| 1× | 1.7 | 2.4 | 4.8 | 11.7 |
| 1.05× | – | 3.8 | – | – |
| 1.1× | – | – | – | – |
| 1.2× | – | – | – | – |

**PID (full authority)**

| mass \ wind [m/s²] | 0 | 0.5 | 1 | 1.5 |
|---|---|---|---|---|
| 0.8× | 4.3 | 4.5 | 5.1 | 5.8 |
| 0.9× | 2.9 | 3.0 | 3.8 | 4.4 |
| 0.95× | 2.2 | 2.6 | 3.3 | 4.4 |
| 1× | 2.0 | 2.3 | 3.1 | 4.1 |
| 1.05× | 2.0 | 2.2 | 3.1 | 4.1 |
| 1.1× | 2.5 | 2.8 | 3.5 | 4.5 |
| 1.2× | 4.2 | 4.4 | 5.0 | 5.7 |

### Motor delay (nominal mass, no wind)

| Controller | 0 steps (0 ms) | 1 step (33 ms) | 2 steps (66 ms) | 3 steps (99 ms) |
|---|---|---|---|---|
| PPO | 0% crash, 0.3 cm | 100% crash, – | 100% crash, – | 100% crash, – |
| PID | 0% crash, 1.7 cm | 100% crash, – | 100% crash, – | 100% crash, – |
| PID (full authority) | 0% crash, 2.0 cm | 100% crash, – | 100% crash, – | 100% crash, – |

Thrust headroom: the RL action space (and the clipped PID) can only command ±5% RPM, i.e. 0.90–1.10× hover thrust, so with ±10% mass there is almost no margin left and at 0.8× / 1.2× the drone physically cannot hold altitude (it climbs out of the arena or sinks to the ground).
