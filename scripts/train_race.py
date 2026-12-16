"""Train a PPO gate racer on :class:`quadrl.envs.GateRaceEnv` (Phase 2).

Warm start from the smooth hover policy (its 111 observation columns are copied,
the 5 racing columns start at zero, see ``quadrl/warmstart.py``) or train from
scratch with the same budget:

    python scripts/train_race.py --init-from models/hover_smooth_ppo.zip --reset-critic --init-log-std -1.6
    python scripts/train_race.py --name race_scratch
    python scripts/train_race.py --timesteps 4000 --n-envs 2        # smoke test

Training draws one of ``--tracks`` per episode. A linear curriculum widens the
gate jitter (position, yaw) and the mild domain randomisation (``RACE_DR``:
mass ±10%, wind <= 0.5 m/s^2 + gusts, motor lag <= 30 ms, delay <= 8 ms, half the
Phase 3 sensor noise) from ``--curriculum-start`` to full over
``--curriculum-frac`` of training. The racing smoothness shaping (``RACE_SMOOTH``)
is on from the start for a warm start (the hover notes: chatter is hard to
unlearn) and ramps in over ``--smooth-ramp-frac`` from scratch.

Checkpoints are saved every ``--checkpoint-freq`` steps; pick the final model
with ``scripts/eval_race.py --select`` (>= 20 episodes), not the callback's
5-episode ``best_model``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

# Must run before NumPy is imported: one OpenBLAS thread per process on Windows
# (keeps --subproc workers small; see quadrl/_platform.py).
from quadrl._platform import limit_blas_threads

limit_blas_threads()

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from quadrl.envs import GateRaceEnv
from quadrl.randomization import RACE_DR, randomized
from quadrl.warmstart import warm_start_ppo


class RaceCurriculum(BaseCallback):
    """Ramp gate jitter + DR level from ``start`` to 1 and the shaping scale from ``smooth_start`` to 1."""

    def __init__(self, total, frac, start, jitter_pos, jitter_yaw, dr, smooth_frac, smooth_start):
        super().__init__()
        self.total, self.frac, self.start = total, frac, start
        self.jp, self.jy, self.dr = jitter_pos, jitter_yaw, dr
        self.smooth_frac, self.smooth_start = smooth_frac, smooth_start
        self.level = self.slevel = None

    @staticmethod
    def _ramp(n, total, frac, start):
        return 1.0 if frac <= 0 else min(1.0, start + (1 - start) * n / (frac * total))

    def _apply(self):
        lvl = round(self._ramp(self.num_timesteps, self.total, self.frac, self.start), 2)
        if lvl != self.level:
            self.level = lvl
            self.training_env.env_method(
                "set_track_params", gate_jitter_pos=lvl * self.jp, gate_jitter_yaw=lvl * self.jy
            )
            if self.dr is not None:
                self.training_env.env_method("set_randomization", self.dr.scaled(lvl))
        sl = round(self._ramp(self.num_timesteps, self.total, self.smooth_frac, self.smooth_start), 2)
        if sl != self.slevel:
            self.slevel = sl
            self.training_env.env_method("set_smooth_scale", sl)
        self.logger.record("curriculum/level", self.level)
        self.logger.record("smooth/scale", self.slevel)

    def _on_training_start(self):
        self._apply()

    def _on_rollout_start(self):
        self._apply()

    def _on_step(self):
        return True


class RaceStats(BaseCallback):
    """Log gates passed / finish rate of finished training episodes."""

    def __init__(self):
        super().__init__()
        self.buf = []

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.buf.append(
                    (
                        info.get("gates_passed", 0) / max(info.get("gates_total", 1), 1),
                        float(info.get("finished", False)),
                        float(info.get("crashed", False)),
                    )
                )
        return True

    def _on_rollout_end(self):
        if self.buf:
            g, f, c = np.mean(self.buf[-100:], axis=0)
            self.logger.record("race/gate_frac", g)
            self.logger.record("race/finish_rate", f)
            self.logger.record("race/crash_rate", c)


def prepare_finetune(model: PPO, reset_critic: bool, init_log_std: float | None) -> None:
    """Re-initialise the value network and / or raise the exploration std (as in train_waypoint.py)."""
    policy = model.policy
    if reset_critic:
        for module, gain in ((policy.mlp_extractor.value_net, np.sqrt(2)), (policy.value_net, 1.0)):
            module.apply(lambda m, g=gain: policy.init_weights(m, gain=g))
    if init_log_std is not None:
        with torch.no_grad():
            policy.log_std.clamp_(min=init_log_std)
    policy.optimizer = policy.optimizer_class(policy.parameters(), lr=model.lr_schedule(1), **policy.optimizer_kwargs)


def make_env_kwargs(args) -> dict:
    kw = dict(track=args.tracks, laps=args.laps, episode_len_sec=args.episode_sec)
    if not args.no_dr:
        kw["randomization"] = RACE_DR
    return kw


def env_class(no_dr: bool):
    return GateRaceEnv if no_dr else randomized(GateRaceEnv)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, default=4_000_000, help="total environment steps")
    p.add_argument("--n-envs", type=int, default=8, help="parallel training environments")
    p.add_argument("--seed", type=int, default=0, help="random seed (envs, policy initialisation)")
    p.add_argument("--subproc", action="store_true", help="run envs in subprocesses (faster on multi-core)")
    p.add_argument("--out", type=Path, default=Path("results"), help="output directory")
    p.add_argument("--name", default=None, help="run directory name prefix")
    p.add_argument("--device", default="cpu", help="torch device; PPO with an MLP is usually fastest on CPU")
    p.add_argument("--torch-threads", type=int, default=1, help="torch.set_num_threads")
    p.add_argument("--init-from", type=Path, default=None, help="warm start from this (hover) PPO .zip")
    p.add_argument("--reset-critic", action="store_true", help="warm start: re-initialise the value network")
    p.add_argument("--init-log-std", type=float, default=None, help="warm start: raise log std to at least this")
    p.add_argument("--learning-rate", type=float, default=None, help="default 2e-4 warm start, 3e-4 scratch")
    p.add_argument("--rollout-size", type=int, default=4096, help="samples per PPO update (all envs together)")
    p.add_argument("--batch-size", type=int, default=512, help="PPO minibatch size")
    p.add_argument(
        "--tracks",
        nargs="+",
        default=["circle", "figure8"],
        help="tracks to sample from, one per episode (circle, figure8)",
    )
    p.add_argument("--laps", type=int, default=2, help="laps per race")
    p.add_argument("--episode-sec", type=float, default=25.0, help="episode time limit [s]")
    p.add_argument("--jitter-pos", type=float, default=0.15, help="gate position jitter [m] at full curriculum")
    p.add_argument("--jitter-yaw", type=float, default=0.25, help="gate yaw jitter [rad] at full curriculum")
    p.add_argument("--no-dr", action="store_true", help="train on nominal dynamics")
    p.add_argument(
        "--curriculum-frac",
        type=float,
        default=0.3,
        help="fraction of training over which jitter and randomisation widen to full",
    )
    p.add_argument("--curriculum-start", type=float, default=0.0, help="initial curriculum level (0 = nominal)")
    p.add_argument("--smooth-ramp-frac", type=float, default=None, help="default 0 warm start, 0.25 scratch")
    p.add_argument("--smooth-ramp-start", type=float, default=0.0, help="initial multiplier of the smoothness shaping")
    p.add_argument("--eval-freq", type=int, default=100_000, help="evaluate every N total steps")
    p.add_argument(
        "--checkpoint-freq", type=int, default=250_000, help="save a checkpoint every N total steps (0 = off)"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    torch.set_num_threads(args.torch_threads)
    warm = args.init_from is not None
    lr = args.learning_rate or (2e-4 if warm else 3e-4)
    name = args.name or ("race_ft" if warm else "race_scratch")
    run_dir = args.out / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cls = env_class(args.no_dr)
    kw = make_env_kwargs(args)
    vec_cls = SubprocVecEnv if args.subproc else DummyVecEnv
    train_env = make_vec_env(cls, n_envs=args.n_envs, seed=args.seed, vec_env_cls=vec_cls, env_kwargs=kw)
    eval_kw = dict(kw, gate_jitter_pos=args.jitter_pos, gate_jitter_yaw=args.jitter_yaw)
    eval_env = make_vec_env(cls, n_envs=1, seed=args.seed + 1000, env_kwargs=eval_kw)

    n_steps = max(args.rollout_size // args.n_envs, 8)
    common = dict(
        n_steps=n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        learning_rate=lr,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        tensorboard_log=str(args.out),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )
    if warm:
        model = warm_start_ppo(args.init_from, train_env, **common)
        prepare_finetune(model, args.reset_critic, args.init_log_std)
        print(
            f"warm start from {args.init_from}: lr={lr} reset_critic={args.reset_critic} "
            f"log_std={model.policy.log_std.detach().numpy().round(2)}"
        )
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.0),
            **common,
        )
    smooth_frac = args.smooth_ramp_frac if args.smooth_ramp_frac is not None else (0.0 if warm else 0.25)

    callbacks = [
        RaceCurriculum(
            args.timesteps,
            args.curriculum_frac,
            args.curriculum_start,
            args.jitter_pos,
            args.jitter_yaw,
            None if args.no_dr else RACE_DR,
            smooth_frac,
            args.smooth_ramp_start,
        ),
        RaceStats(),
        EvalCallback(
            eval_env,
            best_model_save_path=str(run_dir),
            log_path=str(run_dir),
            eval_freq=max(args.eval_freq // args.n_envs, 1),
            n_eval_episodes=5,
            deterministic=True,
        ),
    ]
    if args.checkpoint_freq > 0:
        callbacks.append(
            CheckpointCallback(
                max(args.checkpoint_freq // args.n_envs, 1), str(run_dir / "checkpoints"), name_prefix="model"
            )
        )
    model.learn(total_timesteps=args.timesteps, callback=callbacks, tb_log_name=run_dir.name, reset_num_timesteps=True)
    model.save(run_dir / "final_model")
    print(f"\nSaved models to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
