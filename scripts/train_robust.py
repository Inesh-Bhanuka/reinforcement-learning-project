"""Train a robust PPO hover policy with domain randomisation (Phase 3).

The policy flies :class:`quadrl.envs.RobustHoverEnv` (+/-25% RPM authority,
48 Hz control, leaky position-error integral in the observation) while every
episode draws a new mass, wind + gusts, motor lag / delay, per-motor thrust
factors and sensor noise from ``ROBUST_TRAIN_CONFIG``. The policy is never told
the sampled parameters. A linear curriculum widens the ranges from
``--curriculum-start`` x the full width to the full width over the first
``--curriculum-frac`` of training.

Examples
--------
    python scripts/train_robust.py                          # 4M steps, 8 envs
    python scripts/train_robust.py --no-integral            # ablation: DR, no integral obs
    python scripts/train_robust.py --no-randomization       # ablation: integral obs, nominal dynamics
    python scripts/train_robust.py --timesteps 2000 --n-envs 2   # smoke test
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# See train_hover.py: one OpenBLAS thread per process on Windows, set before NumPy loads.
if sys.platform == "win32":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from quadrl.envs import RobustHoverEnv
from quadrl.randomization import ROBUST_TRAIN_CONFIG, RandomizationConfig, randomized


class CurriculumCallback(BaseCallback):
    """Linearly widen the randomisation ranges over the first part of training."""

    def __init__(self, cfg: RandomizationConfig, total: int, frac: float, start: float):
        super().__init__()
        self.cfg, self.total, self.frac, self.start = cfg, total, frac, start
        self.level = None

    def _level(self) -> float:
        if self.frac <= 0:
            return 1.0
        return float(min(1.0, self.start + (1.0 - self.start) * self.num_timesteps / (self.frac * self.total)))

    def _apply(self) -> None:
        level = round(self._level(), 2)
        if level != self.level:
            self.level = level
            self.training_env.env_method("set_randomization", self.cfg.scaled(level))
        self.logger.record("curriculum/level", self.level)

    def _on_training_start(self) -> None:
        self._apply()

    def _on_rollout_start(self) -> None:
        self._apply()

    def _on_step(self) -> bool:
        return True


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, default=4_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subproc", action="store_true", help="run envs in subprocesses (faster on multi-core)")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--name", default="hover_robust_ppo", help="run directory prefix")
    p.add_argument("--device", default="cpu", help="PPO with an MLP is usually fastest on CPU")
    p.add_argument("--no-integral", action="store_true", help="ablation: drop the error-integral observation")
    p.add_argument("--no-randomization", action="store_true", help="ablation: train on nominal dynamics")
    p.add_argument("--curriculum-frac", type=float, default=0.25,
                   help="fraction of training over which the ranges widen to full (0 = no curriculum)")
    p.add_argument("--curriculum-start", type=float, default=0.3, help="initial fraction of the full ranges")
    p.add_argument("--eval-freq", type=int, default=50_000, help="evaluate every N total steps")
    p.add_argument("--rollout-size", type=int, default=4096, help="samples per PPO update (all envs together)")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--torch-threads", type=int, default=1)
    return p.parse_args(argv)


def main(argv=None) -> Path:
    args = parse_args(argv)
    torch.set_num_threads(args.torch_threads)
    run_dir = args.out / f"{args.name}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = RandomizationConfig() if args.no_randomization else ROBUST_TRAIN_CONFIG
    env_cls = randomized(RobustHoverEnv)
    env_kwargs = dict(randomization=cfg, integral_obs=not args.no_integral)
    vec_cls = SubprocVecEnv if args.subproc else DummyVecEnv
    train_env = make_vec_env(env_cls, n_envs=args.n_envs, seed=args.seed, vec_env_cls=vec_cls, env_kwargs=env_kwargs)
    # Evaluate on the full training distribution from the start (no curriculum).
    eval_env = make_vec_env(env_cls, n_envs=1, seed=args.seed + 1000, env_kwargs=env_kwargs)

    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=max(args.rollout_size // args.n_envs, 8),  # 4096 samples per update: DR makes gradients noisier
        batch_size=args.batch_size,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        # The action is now +/-25% RPM: start exploring at ~+/-9% (std 0.37) instead of +/-25%,
        # comparable to the nominal agent's initial +/-5%, or random policies just flip.
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.0),
        tensorboard_log=str(args.out),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(run_dir),
            log_path=str(run_dir),
            eval_freq=max(args.eval_freq // args.n_envs, 1),
            n_eval_episodes=10,
            deterministic=True,
        )
    ]
    if not args.no_randomization and args.curriculum_frac > 0:
        callbacks.insert(0, CurriculumCallback(cfg, args.timesteps, args.curriculum_frac, args.curriculum_start))

    model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name=run_dir.name)
    model.save(run_dir / "final_model")
    print(f"\nSaved models to {run_dir}  (best_model.zip, final_model.zip)")
    return run_dir


if __name__ == "__main__":
    main()
