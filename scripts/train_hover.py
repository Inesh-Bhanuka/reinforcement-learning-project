"""Train a PPO hover policy with Stable-Baselines3.

Examples
--------
    python scripts/train_hover.py                       # 1M steps, 8 envs
    python scripts/train_hover.py --timesteps 200000    # quick smoke run
    tensorboard --logdir results                        # watch training
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# On Windows, NumPy and SciPy each load their own OpenBLAS, which commits ~30 MB
# per thread up front: ~1 GB per process on a 16-thread CPU. With --subproc every
# worker pays that, and once the system's commit limit is hit PyBullet dies with
# an uncaught C++ exception (seen here as EOFError). The envs do no heavy linear
# algebra, so one BLAS thread is enough. This must run before NumPy is imported;
# the workers inherit it. PyTorch's own threading is not affected.
if sys.platform == "win32":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from quadrl.envs import HoverEnv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subproc", action="store_true", help="run envs in subprocesses (faster on multi-core)")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--device", default="cpu", help="PPO with an MLP is usually fastest on CPU")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.out / f"hover_ppo_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    vec_cls = SubprocVecEnv if args.subproc else DummyVecEnv
    train_env = make_vec_env(HoverEnv, n_envs=args.n_envs, seed=args.seed, vec_env_cls=vec_cls)
    eval_env = make_vec_env(HoverEnv, n_envs=1, seed=args.seed + 1000)

    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=max(2048 // args.n_envs, 64),  # ~2048 samples per update in total
        batch_size=256,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
        tensorboard_log=str(args.out),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir),
        log_path=str(run_dir),
        eval_freq=max(10_000 // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    model.learn(total_timesteps=args.timesteps, callback=eval_cb, tb_log_name=run_dir.name)
    model.save(run_dir / "final_model")
    print(f"\nSaved models to {run_dir}  (best_model.zip, final_model.zip)")


if __name__ == "__main__":
    main()
