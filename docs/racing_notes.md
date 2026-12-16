# Phase 2 notes: gate racing

Code: `quadrl/envs/gate_race_env.py`, `quadrl/baselines/race_pid.py`, `quadrl/warmstart.py`,
`scripts/train_race.py`, `scripts/eval_race.py`, `scripts/plot_race.py`. Design details are in the
docstring of `gate_race_env.py`; this file records the setup and the results.

## Environment

- **Tracks.** `circle`: 6 gates on a 1.2 m ring, heights 0.8–1.2 m. `figure8`: two 0.8 m lobes with 3 gates each,
  heights 0.75–1.25 m. Gates have a 0.6 m square opening. Races are 2 laps (12 gates).
- **Dynamics.** Built on the Phase 3 stack: ±25% RPM, 48 Hz control, error integral (reset at every gate) and the smoothness terms
  (without the precision bonus and extra-tilt term, which would fight racing).
- **Gate passing.** The drone's path segment must cross the gate plane, in the flight direction, inside the opening.
  Touching the frame (6 cm drone radius, 4 cm bars) is a crash. Gates are geometric, not PyBullet bodies.
- **Reward.** Progress towards the next gate centre, a one-off bonus per gate, a time cost every step, and a crash
  penalty that also charges the time cost of every remaining step. Progress telescopes, so a finished race's return is
  a constant minus the time cost times its length: **faster is strictly better**, and crashing early never pays.
- **Observation (1, 116).** The hover policy's 111 entries with the next gate centre as the target, plus the next
  gate's heading (cos, sin) and the position of the gate after next. `quadrl.warmstart.expand_policy_obs` loads the
  111-input smooth hover policy with zero weights on the 5 new inputs, so training starts from a working hover controller.

## Training

- Fine-tune from `models/hover_smooth_ppo.zip` vs from scratch, same budget, 8 envs each, run in parallel.
- Both used a curriculum that ramps in gate jitter (±15 cm, ±0.25 rad) and mild domain randomisation (`RACE_DR`:
  mass ±10%, wind ≤ 0.5 m/s² + gusts, motor lag ≤ 30 ms, delay ≤ 8 ms, ±3% motor spread, sensor noise) over the first 30%.
- Both runs stopped at 2.4M of the planned 4M steps when the session was interrupted.
- Checkpoints were ranked with `eval_race.py --select` (finish rate, then race time). The committed racer
  `models/race_ppo.zip` is the fine-tune at 750k steps: 30/30 races finished in the selection run.

**Learning curve.** The fine-tune finishes races from 0.5M steps; from scratch never finishes more than 40%.
The fine-tune's finish rate then drops to 50–60% once the curriculum reaches full jitter and randomisation
(around 1M steps), recovers at 1.75M, and drops again. The policy hasn't yet learned to race reliably under the
full perturbation. That is the main open problem (see below).

## Results (nominal dynamics, 20 episodes per track, training seed 0)

Seed 0 only; the [multi-seed check](#multi-seed-check-3-training-seeds-per-configuration) below gives the spread
over three training seeds and revises the speed and smoothness comparison with the PID.

| Track | Controller | Finished | Race time (2 laps) | Best lap | Max speed | Smoothness |
|---|---|---|---|---|---|---|
| circle | **PPO racer** | 100% | 10.46 s | 4.98 s | 2.49 m/s | **1.60** |
| circle | PID racer | 100% | **9.57 s** | **4.25 s** | 2.52 m/s | 7.00 |
| circle | PPO from scratch | 100% | 24.15 s | 10.83 s | 1.83 m/s | 2.41 |
| circle | Hover policy, zero-shot | 0% (crashes) | – | – | – | – |
| figure8 | **PPO racer** | 100% | 12.42 s | 5.69 s | 2.93 m/s | **1.31** |
| figure8 | PID racer | 100% | **12.02 s** | 5.73 s | 2.84 m/s | 6.79 |
| figure8 | PPO from scratch | 0% (65% crash) | – | – | – | – |
| figure8 | Hover policy, zero-shot | 0% (crashes) | – | – | – | – |

Smoothness = mean |Δcommand| per control step in % of hover RPM. The from-scratch row uses that run's best
checkpoint by the training-time evaluation.

- **The PPO racer finishes every race and is within 3–9% of the tuned PID's time**, with 4–5× smoother motor commands.
  The PID is still faster, by 0.4 s on the figure-8 and 0.9 s on the circle.
- **Warm-starting from the hover policy is what makes it work.** From scratch, the same budget gives a racer
  that is 2.3× slower on the circle and can't finish the figure-8.
- The hover policy on its own (zero-shot, ignoring the 5 racing inputs) passes about 3 of the 12 gates, then crashes on the sharp
  turns: it was never trained to fly fast.

## Multi-seed check (3 training seeds per configuration)

Full tables: [figures/seeds_summary.md](figures/seeds_summary.md) (`scripts/aggregate_seeds.py`).

- **Runs.** Fine-tune and from-scratch seeds 1 and 2 with the original settings (8 envs, defaults of
  `train_race.py`, the 4M schedule so the curriculum ramps identically) but stopped at 1.25M steps, checkpoints
  every 250k. Seed 0 of both was re-run the same way: the fine-tune re-run is bit-identical to `race_ppo.zip`
  at 750k, so training is deterministic per seed. The original from-scratch model was not committed; its re-run
  (`race_scratch_ppo_s0.zip`) is the seed-0 scratch policy here.
- **Selection.** `eval_race.py --select`, 15 nominal episodes per track (seeds 0–14), finish rate then race
  time; ties between checkpoints that finish nothing are broken by gates passed. Picked: fine-tune 0.75M /
  0.75M / 1.0M, scratch 1.0M / 1.0M / 1.25M.
- **Evaluation.** 20 nominal episodes per track (seeds 0–19), the same for every policy.

| Track | Controller | Finished | Race time (2 laps) | Smoothness |
|---|---|---|---|---|
| circle | PPO fine-tune (s0 / s1 / s2) | 100% / 100% / 100% | 10.46 / 9.82 / 9.47 s (**9.92 ± 0.50**) | 1.60 / 1.92 / 2.54 (2.02 ± 0.48) |
| circle | PPO from scratch | 80% / 0% / 0% (27 ± 46%) | 22.52 s (seed 0 only) | 2.02 ± 1.46 |
| circle | PID racer | 100% | 9.57 s | 7.00 |
| figure8 | PPO fine-tune (s0 / s1 / s2) | 100% / 100% / 100% | 12.42 / 12.02 / 12.46 s (**12.30 ± 0.24**) | 1.31 / 1.61 / 2.09 (1.67 ± 0.39) |
| figure8 | PPO from scratch | 0% / 0% / 0% | – | 1.73 ± 1.20 |
| figure8 | PID racer | 100% | 12.02 s | 6.79 |

(mean ± sample std over training seeds; smoothness in % hover RPM per step)

- **Warm start vs scratch holds for every seed.** All three fine-tunes finish every nominal race on both tracks.
  No scratch seed finishes a figure-8 race, and only seed 0 finishes circle races (80%, at 2.3× the time). Over
  the learning curve the fine-tunes average 67–100% finishes from 0.25M steps on; scratch stays at 0% until 1M
  and never passes 40% (one seed) within 1.25M.
- **Speed vs PID needs softening.** Seed 0 was the slowest fine-tune on the circle. Seed 2 is 1% *faster* than the
  PID on the circle (9.47 vs 9.57 s), seed 1 ties it on the figure-8 (12.02 s). On average the racer is 4% slower on
  the circle and 2% slower on the figure-8, with a seed-to-seed spread (±0.5 s / ±0.24 s) as large as the gap.
  Fair summary: *on par with the tuned PID, within about ±5%*.
- **Smoothness gap is smaller than seed 0 suggested.** The faster seeds are rougher: 1.3–2.5% vs 6.8–7.0% for the
  PID, so **3–5× smoother** (seed 0 alone: 4–5×).
- **Learning-curve dips are seed-dependent.** Every fine-tune seed has at least one checkpoint at 50–60% finishes
  between 0.25M and 1.25M (seed 0 at 0.25M and 1.0–1.25M, seed 1 at 1.25M, seed 2 at 0.25M and 0.75M), so the instability
  under the full curriculum is not a one-seed artefact, but its timing is.

![learning curve over seeds](figures/race_learning_curve_seeds.png)
![race times over seeds](figures/race_times_seeds.png)

## Under mild perturbation (`RACE_DR`, 10 episodes per track)

| Track | Controller | Finished | Crashed |
|---|---|---|---|
| circle | PPO racer | 20% | 70% |
| circle | PID racer | 40% | 60% |
| figure8 | PPO racer | 0% | 100% |
| figure8 | PID racer | 10% | 90% |

Over the three fine-tune seeds (same 10 episodes per track): circle 20% / 70% / 50% finished
(47 ± 25%), figure-8 0% / 60% / 10% (23 ± 32%). Seed 0 is the *least* robust of the three, and seed 1 finishes
most races, but none is reliable. At racing speed (2.5–3 m/s through 0.6 m gates) **neither controller is robust yet**. The hover robustness
from Phase 3 doesn't carry over automatically. This matches the learning curve: performance drops once
training reaches the full perturbation.

## Next steps

- Train longer with a slower curriculum (or keep the perturbation fixed at a lower level), and pick checkpoints on a
  perturbed evaluation set.
- Add the speed/time trade-off explicitly: a racer that slows down under uncertainty would finish more often.
- Train the from-scratch racer for the full 4M steps on several seeds: the multi-seed check stops at 1.25M, so
  it shows that scratch is far behind at equal budget, not that it can never catch up.
