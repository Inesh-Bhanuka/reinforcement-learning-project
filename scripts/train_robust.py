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

Smoothness shaping (see docs/smoothness_notes.md): ``--smooth`` adds the
``SMOOTH_PRESET`` action-rate / jerk / attitude / precision terms of
:class:`quadrl.envs.robust_env.SmoothWeights` (individual weights can be
overridden), ramped in linearly from ``--smooth-ramp-start`` x to full strength
over the first ``--smooth-ramp-frac`` of training. ``--init-model`` fine-tunes an
existing policy instead of starting from scratch:

    python scripts/train_robust.py --smooth --name hover_smooth_scratch_ppo
    python scripts/train_robust.py --smooth --init-model models/hover_robust_ppo.zip \\
        --timesteps 2000000 --learning-rate 1e-4 --curriculum-frac 0 --smooth-ramp-frac 0.1 \\
        --name hover_smooth_ft_ppo
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

# Must run before NumPy is imported: one OpenBLAS thread per process on Windows
# (keeps --subproc workers small; see quadrl/_platform.py).
from quadrl._platform import limit_blas_threads

limit_blas_threads()

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from quadrl.envs import RobustHoverEnv
from quadrl.envs.robust_env import SMOOTH_PRESET, SmoothWeights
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


class SmoothRampCallback(BaseCallback):
    """Linearly ramp the smoothness shaping (``smooth_scale``) from ``start`` to 1 over ``frac`` of training."""

    def __init__(self, total: int, frac: float, start: float):
        super().__init__()
        self.total, self.frac, self.start = total, frac, start
        self.level = None

    def _apply(self) -> None:
        lvl = (
            1.0
            if self.frac <= 0
            else min(1.0, self.start + (1 - self.start) * self.num_timesteps / (self.frac * self.total))
        )
        lvl = round(lvl, 2)
        if lvl != self.level:
            self.level = lvl
            self.training_env.env_method("set_smooth_scale", lvl)
        self.logger.record("smooth/scale", self.level)

    def _on_training_start(self) -> None:
        self._apply()

    def _on_rollout_start(self) -> None:
        self._apply()

    def _on_step(self) -> bool:
        return True


def smooth_weights_from_args(args) -> SmoothWeights | None:
    if not args.smooth:
        return None
    over = {k: getattr(args, f"smooth_{k}") for k in ("rate", "jerk", "tilt", "spin", "precision", "precision_scale")}
    return SmoothWeights(**{k: (getattr(SMOOTH_PRESET, k) if v is None else v) for k, v in over.items()})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, default=4_000_000, help="total environment steps")
    p.add_argument("--n-envs", type=int, default=8, help="parallel training environments")
    p.add_argument("--seed", type=int, default=0, help="random seed (envs, policy initialisation)")
    p.add_argument("--subproc", action="store_true", help="run envs in subprocesses (faster on multi-core)")
    p.add_argument("--out", type=Path, default=Path("results"), help="output directory")
    p.add_argument("--name", default="hover_robust_ppo", help="run directory prefix")
    p.add_argument("--device", default="cpu", help="PPO with an MLP is usually fastest on CPU")
    p.add_argument("--no-integral", action="store_true", help="ablation: drop the error-integral observation")
    p.add_argument("--no-randomization", action="store_true", help="ablation: train on nominal dynamics")
    p.add_argument(
        "--curriculum-frac",
        type=float,
        default=0.25,
        help="fraction of training over which the ranges widen to full (0 = no curriculum)",
    )
    p.add_argument("--curriculum-start", type=float, default=0.3, help="initial fraction of the full ranges")
    p.add_argument("--eval-freq", type=int, default=50_000, help="evaluate every N total steps")
    p.add_argument("--rollout-size", type=int, default=4096, help="samples per PPO update (all envs together)")
    p.add_argument("--batch-size", type=int, default=512, help="PPO minibatch size")
    p.add_argument("--torch-threads", type=int, default=1, help="torch.set_num_threads")
    p.add_argument("--learning-rate", type=float, default=3e-4, help="Adam learning rate")
    p.add_argument("--checkpoint-freq", type=int, default=0, help="save a checkpoint every N total steps (0 = off)")
    p.add_argument("--init-model", type=Path, default=None, help="fine-tune this saved PPO policy instead of a new one")
    g = p.add_argument_group("smoothness shaping")
    p.add_argument(
        "--reset-log-std",
        type=float,
        default=None,
        help="with --init-model: reset the policy's exploration log std (the robust policy's has collapsed to ~-3)",
    )
    g.add_argument("--smooth", action="store_true", help="add the SMOOTH_PRESET reward terms")
    for k, help_ in [
        ("rate", "weight on ||delta u|| (u = fraction of hover RPM)"),
        ("jerk", "weight on ||second difference of u||"),
        ("tilt", "extra weight on |roll| + |pitch| [rad]"),
        ("spin", "extra weight on ||body rate|| [rad/s]"),
        ("precision", "weight of the exp(-dist / precision-scale) bonus"),
        ("precision-scale", "decay length [m] of the precision bonus"),
    ]:
        g.add_argument(
            f"--smooth-{k}" if k != "precision-scale" else "--precision-scale",
            dest=f"smooth_{k.replace('-', '_')}",
            type=float,
            default=None,
            help=f"{help_} (default: SMOOTH_PRESET)",
        )
    g.add_argument(
        "--smooth-ramp-frac",
        type=float,
        default=0.25,
        help="fraction of training over which the shaping ramps in (0 = full from the start)",
    )
    g.add_argument("--smooth-ramp-start", type=float, default=0.0, help="initial multiplier of the shaping")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    torch.set_num_threads(args.torch_threads)
    run_dir = args.out / f"{args.name}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = RandomizationConfig() if args.no_randomization else ROBUST_TRAIN_CONFIG
    env_cls = randomized(RobustHoverEnv)
    smooth = smooth_weights_from_args(args)
    env_kwargs = dict(randomization=cfg, integral_obs=not args.no_integral, smooth_weights=smooth)
    print(f"smoothness shaping: {smooth}")
    vec_cls = SubprocVecEnv if args.subproc else DummyVecEnv
    train_env = make_vec_env(env_cls, n_envs=args.n_envs, seed=args.seed, vec_env_cls=vec_cls, env_kwargs=env_kwargs)
    # Evaluate on the full training distribution from the start (no curriculum).
    eval_env = make_vec_env(env_cls, n_envs=1, seed=args.seed + 1000, env_kwargs=env_kwargs)

    n_steps = max(args.rollout_size // args.n_envs, 8)  # 4096 samples per update: DR makes gradients noisier
    if args.init_model is not None:
        # Fine-tune: keep the policy *and* critic weights (the critic adapts to the added terms), but use this
        # run's rollout size, learning rate and logging.
        model = PPO.load(
            str(args.init_model),
            env=train_env,
            device=args.device,
            custom_objects={
                "learning_rate": args.learning_rate,
                "lr_schedule": lambda _: args.learning_rate,
                "n_steps": n_steps,
                "batch_size": args.batch_size,
            },
            tensorboard_log=str(args.out),
            seed=args.seed,
            verbose=1,
        )
        if args.reset_log_std is not None:
            with torch.no_grad():
                model.policy.log_std.fill_(args.reset_log_std)
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            n_steps=n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            learning_rate=args.learning_rate,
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
    if smooth is not None:
        callbacks.insert(0, SmoothRampCallback(args.timesteps, args.smooth_ramp_frac, args.smooth_ramp_start))
    if args.checkpoint_freq > 0:
        callbacks.append(
            CheckpointCallback(
                max(args.checkpoint_freq // args.n_envs, 1), str(run_dir / "checkpoints"), name_prefix="model"
            )
        )

    model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name=run_dir.name, reset_num_timesteps=True)
    model.save(run_dir / "final_model")
    print(f"\nSaved models to {run_dir}  (best_model.zip, final_model.zip)")
    return run_dir


if __name__ == "__main__":
    main()
