# Multi-seed study: status

Working log for the multi-seed re-runs (training seeds 0, 1, 2; evaluation seeds fixed).
Final tables: [figures/seeds_summary.md](figures/seeds_summary.md).

| Item | Status |
|---|---|
| P1 race fine-tune s1, s2 (8 envs, 4M schedule, stopped at ~1.25M) | training |
| P1 race scratch s0 (re-run, original model not in repo), s1, s2 | s0 training, s1/s2 queued |
| P2 smooth robust hover s1, s2 (`train_robust.py --smooth`, 4M) | training |
| P3 nominal hover s1, s2 (`train_hover.py`, 1M) | queued |
| P4 waypoints | not started |
