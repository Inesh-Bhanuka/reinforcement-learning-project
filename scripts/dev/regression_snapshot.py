"""Behavioural regression snapshot: roll out every committed policy and baseline, hash the result.

Each *case* builds an environment, rolls out one controller for a fixed number of
control steps from fixed seeds and records the reset observation, every
observation, action, reward, termination flag and info dict. The snapshot stores
SHA-256 hashes of those arrays (exact, bit-level) and, optionally, the arrays
themselves (for a tolerance-based comparison on other machines).

It covers the nominal envs (hover, waypoints, gate racing on both tracks), the
robust stack with domain randomisation and a fixed seed (mass, wind + gusts,
motor lag / delay, thrust spread, sensor noise: every random draw in the env),
the smoothness reward, gate jitter, the PID baselines and, with ``--models``,
a deterministic prediction of every ``models/*.zip`` on a fixed observation.

    python scripts/dev/regression_snapshot.py --out results/regression/before.json          # full
    python scripts/dev/regression_snapshot.py --check results/regression/before.json         # compare
    python scripts/dev/regression_snapshot.py --fast --arrays tests/data/regression_fast.npz  # test fixture

The fast variant (a few steps per case) runs in ``tests/test_regression.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"

#: Control steps per case: fast (pytest) and full (end-to-end check).
FAST_STEPS = 12
FULL_STEPS = 1200


def _hash(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()[:16]


def _info_hash(infos: list[dict]) -> str:
    return hashlib.sha256(json.dumps(infos, sort_keys=True, default=repr).encode()).hexdigest()[:16]


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


# --------------------------------------------------------------------------- cases
def _cases() -> dict[str, Callable[[], tuple]]:
    """name -> factory returning (env, controller). Imports are local so ``--help`` is fast."""
    from quadrl.baselines import FullAuthorityHoverEnv, PIDController
    from quadrl.baselines.race_pid import PID_BEST, RacePIDController
    from quadrl.envs import GateRaceEnv, HoverEnv, RobustHoverEnv, RobustWaypointEnv, WaypointEnv
    from quadrl.envs.robust_env import SMOOTH_PRESET
    from quadrl.randomization import RandomizationConfig, randomized
    from quadrl.rollout import PPOController

    # Literal copies of the training distributions, so this script does not depend on where they live.
    robust_dr = RandomizationConfig(mass_scale=(0.8, 1.2), wind_accel=(0.0, 1.5), gust_std_accel=0.2,
                                    gust_tau=0.5, motor_delay_phys=(0, 4), motor_tau=(0.0, 0.05),
                                    motor_efficiency=(0.95, 1.05), obs_noise=1.0)
    race_dr = RandomizationConfig(mass_scale=(0.9, 1.1), wind_accel=(0.0, 0.5), gust_std_accel=0.1,
                                  motor_delay_phys=(0, 2), motor_tau=(0.0, 0.03), motor_efficiency=(0.97, 1.03),
                                  obs_noise=0.5)
    phase1_dr = RandomizationConfig(mass_scale=(0.9, 1.1), wind_accel=(0.0, 1.0), gust_std_accel=0.3,
                                    motor_delay_steps=(0, 2))

    def ppo(name):
        return PPOController(MODELS / f"{name}.zip", name=name)

    return {
        "hover_ppo": lambda: (HoverEnv(), ppo("hover_ppo")),
        "hover_pid": lambda: (HoverEnv(), PIDController()),
        "hover_pid_naive": lambda: (HoverEnv(), PIDController(max_setpoint_dist=None)),
        "hover_pid_full": lambda: (FullAuthorityHoverEnv(), PIDController(clip=False)),
        "hover_pid_dr_phase1": lambda: (randomized(HoverEnv)(randomization=phase1_dr), PIDController()),
        "hover_robust_ppo": lambda: (RobustHoverEnv(), ppo("hover_robust_ppo")),
        "hover_robust_ppo_dr": lambda: (randomized(RobustHoverEnv)(randomization=robust_dr), ppo("hover_robust_ppo")),
        "hover_smooth_ppo_dr": lambda: (
            randomized(RobustHoverEnv)(randomization=robust_dr, smooth_weights=SMOOTH_PRESET),
            ppo("hover_smooth_ppo"),
        ),
        "hover_pid25_dr": lambda: (randomized(RobustHoverEnv)(randomization=robust_dr), PIDController()),
        "waypoint_ppo": lambda: (WaypointEnv(), ppo("waypoint_ppo")),
        "waypoint_scratch_ppo": lambda: (WaypointEnv(), ppo("waypoint_scratch_ppo")),
        "waypoint_timed_pid": lambda: (WaypointEnv(mode="timed"), PIDController()),
        "robust_waypoint_pid": lambda: (RobustWaypointEnv(integral_keep_on_target_change=0.5, error_history=2),
                                        PIDController()),
        "race_ppo_circle": lambda: (GateRaceEnv(track="circle"), ppo("race_ppo")),
        "race_ppo_figure8": lambda: (GateRaceEnv(track="figure8"), ppo("race_ppo")),
        "race_ppo_dr_jitter": lambda: (
            randomized(GateRaceEnv)(randomization=race_dr, track=["circle", "figure8"], gate_jitter_pos=0.15,
                                    gate_jitter_yaw=0.25),
            ppo("race_ppo"),
        ),
        "race_pid_figure8": lambda: (GateRaceEnv(track="figure8"), RacePIDController(**PID_BEST, name="PID racer")),
    }


SEEDS = (0, 7)


def run_case(make: Callable[[], tuple], steps: int, seeds=SEEDS) -> dict[str, np.ndarray | list]:
    """Roll out ``steps`` control steps (resetting on episode end) for each seed; return stacked arrays."""
    env, ctrl = make()
    obs_l, act_l, rew_l, done_l, infos = [], [], [], [], []
    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            ctrl.reset()
            obs_l.append(np.asarray(obs, dtype=np.float64).reshape(-1))
            infos.append(_jsonable(info))
            for _ in range(steps):
                action = np.asarray(ctrl.act(obs, env), dtype=np.float32).reshape(env.action_space.shape)
                obs, reward, terminated, truncated, info = env.step(action)
                obs_l.append(np.asarray(obs, dtype=np.float64).reshape(-1))
                act_l.append(action.reshape(-1))
                rew_l.append(float(reward))
                done_l.append((bool(terminated), bool(truncated)))
                infos.append(_jsonable(info))
                if terminated or truncated:
                    break
            meta = getattr(env, "trajectory_extras", dict)()
            infos.append(_jsonable(meta))
    finally:
        env.close()
    return {
        "obs": np.asarray(obs_l),
        "action": np.asarray(act_l),
        "reward": np.asarray(rew_l),
        "done": np.asarray(done_l),
        "infos": infos,
    }


def model_predictions() -> dict[str, str]:
    """Hash every committed model's deterministic action on fixed observations."""
    from stable_baselines3 import PPO

    out = {}
    for path in sorted(MODELS.glob("*.zip")):
        model = PPO.load(str(path), device="cpu")
        shape = model.observation_space.shape
        rng = np.random.default_rng(0)
        obs = (rng.standard_normal((5, *shape)) * 0.3).astype(np.float32)
        actions = np.stack([model.predict(o, deterministic=True)[0] for o in obs])
        out[path.name] = _hash(actions)
    return out


def snapshot(steps: int, models: bool, only: list[str] | None = None) -> tuple[dict, dict]:
    hashes: dict = {"steps": steps, "seeds": list(SEEDS), "cases": {}}
    arrays: dict[str, np.ndarray] = {}
    for name, make in _cases().items():
        if only and name not in only:
            continue
        r = run_case(make, steps)
        hashes["cases"][name] = {
            "n": len(r["reward"]),
            **{k: _hash(r[k]) for k in ("obs", "action", "reward", "done")},
            "infos": _info_hash(r["infos"]),
        }
        for k in ("obs", "action", "reward", "done"):
            arrays[f"{name}/{k}"] = r[k]
        print(f"{name:24s} {hashes['cases'][name]}", flush=True)
    if models:
        hashes["models"] = model_predictions()
    return hashes, arrays


def compare(new: dict, ref: dict) -> list[str]:
    """Differences between two snapshots (empty list = identical)."""
    diffs = []
    for section in ("cases", "models"):
        a, b = ref.get(section, {}), new.get(section, {})
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                diffs.append(f"{section}/{k}: {a.get(k)} -> {b.get(k)}")
    return diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help=f"{FAST_STEPS} steps per seed instead of {FULL_STEPS}")
    ap.add_argument("--steps", type=int, default=None, help="override the number of control steps per seed")
    ap.add_argument("--no-models", action="store_true", help="skip the per-model prediction hashes")
    ap.add_argument("--case", action="append", default=None, help="run only this case (repeatable)")
    ap.add_argument("--out", type=Path, default=None, help="write the hash snapshot (JSON) here")
    ap.add_argument("--arrays", type=Path, default=None, help="also write the raw arrays (.npz) here")
    ap.add_argument("--check", type=Path, default=None, help="compare against this snapshot; exit 1 on change")
    args = ap.parse_args(argv)

    steps = args.steps or (FAST_STEPS if args.fast else FULL_STEPS)
    hashes, arrays = snapshot(steps, models=not args.no_models, only=args.case)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(hashes, indent=1) + "\n")
        print(f"wrote {args.out}")
    if args.arrays:
        args.arrays.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.arrays, **arrays)
        print(f"wrote {args.arrays}")
    if args.check:
        diffs = compare(hashes, json.loads(args.check.read_text()))
        if diffs:
            print("REGRESSION: snapshot differs from", args.check)
            print("\n".join(diffs))
            return 1
        print(f"identical to {args.check}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
