# Multi-seed study: status

Working log for the multi-seed re-runs (training seeds 0, 1, 2; evaluation seeds fixed).
Tables: [figures/seeds_summary.md](figures/seeds_summary.md) (regenerate with `scripts/aggregate_seeds.py`).

| Item | Status |
|---|---|
| P1 race fine-tune s1, s2 (8 envs, 4M schedule, stopped at 1.25M) | trained, selected: s1 750k, s2 1.0M (`models/race_ppo_s{1,2}.zip`) |
| P1 race scratch s0 (re-run; reproduces the original curve), s1, s2 | s0 trained + selected (1.0M, `models/race_scratch_ppo_s0.zip`); s1/s2 training |
| P1 final eval (20 episodes/track) | waiting for scratch s1/s2 |
| P2 smooth robust hover s1, s2 (`train_robust.py --smooth`, 4M) | training; seed-0 evals done (reproduce the README exactly) |
| P3 nominal hover s1, s2 (`train_hover.py`, 1M) | queued; seed-0 eval done |
| P4 waypoints | not started |
