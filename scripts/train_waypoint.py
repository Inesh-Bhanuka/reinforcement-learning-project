"""Train a PPO waypoint-following policy, from scratch or fine-tuned from the hover model.

WaypointEnv keeps HoverEnv's observation (position relative to the *active*
target), so a hover policy can be loaded as the starting point.

Examples
--------
    python scripts/train_waypoint.py --init-from models/hover_ppo.zip     # fine-tune
    python scripts/train_waypoint.py                                      # from scratch
    python scripts/train_waypoint.py --timesteps 100000 --n-envs 4        # quick smoke run
    tensorboard --logdir results                                          # watch training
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

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from quadrl.envs import WaypointEnv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subproc", action="store_true", help="run envs in subprocesses (faster on multi-core)")
    p.add_argument("--init-from", type=Path, default=None,
                   help="PPO .zip to fine-tune from (e.g. models/hover_ppo.zip); omit to train from scratch")
    p.add_argument("--lr", type=float, default=None,
                   help="learning rate (default: 1e-4 when fine-tuning, 3e-4 from scratch)")
    p.add_argument("--reset-critic", action="store_true",
                   help="fine-tune only: re-initialise the value network (the hover critic is fitted "
                        "to a different reward scale)")
    p.add_argument("--init-log-std", type=float, default=None,
                   help="fine-tune only: raise the policy's log std to at least this value so it "
                        "explores again (the hover policy ends near -2.1, std ~0.12)")
    p.add_argument("--mode", choices=["reach", "timed"], default="reach", help="waypoint advance rule")
    p.add_argument("--eval-freq", type=int, default=20_000, help="evaluate every N total steps")
    p.add_argument("--torch-threads", type=int, default=None, help="torch.set_num_threads (default: torch's)")
    p.add_argument("--name", default=None, help="run directory name prefix")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--device", default="cpu", help="PPO with an MLP is usually fastest on CPU")
    return p.parse_args()


def prepare_finetune(model: PPO, reset_critic: bool, init_log_std: float | None) -> None:
    """Optionally re-initialise the critic and widen the action noise of a loaded policy."""
    import numpy as np

    policy = model.policy
    if reset_critic:
        for module, gain in ((policy.mlp_extractor.value_net, np.sqrt(2)), (policy.value_net, 1.0)):
            module.apply(lambda m, g=gain: policy.init_weights(m, gain=g))
    if init_log_std is not None:
        with torch.no_grad():
            policy.log_std.clamp_(min=init_log_std)
    if reset_critic or init_log_std is not None:
        policy.optimizer.state.clear()  # stale Adam moments for the changed parameters


def main() -> None:
    args = parse_args()
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    finetune = args.init_from is not None
    lr = args.lr if args.lr is not None else (1e-4 if finetune else 3e-4)
    name = args.name or ("waypoint_ft" if finetune else "waypoint_scratch")
    run_dir = args.out / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    env_kwargs = dict(mode=args.mode)
    vec_cls = SubprocVecEnv if args.subproc else DummyVecEnv
    train_env = make_vec_env(WaypointEnv, n_envs=args.n_envs, seed=args.seed, vec_env_cls=vec_cls,
                             env_kwargs=env_kwargs)
    eval_env = make_vec_env(WaypointEnv, n_envs=1, seed=args.seed + 1000, env_kwargs=env_kwargs)

    n_steps = max(2048 // args.n_envs, 64)  # ~2048 samples per update in total
    if finetune:
        # Same network and PPO settings as the hover run; only the env, the
        # rollout length (for this n_envs) and the learning rate change.
        model = PPO.load(
            str(args.init_from),
            env=train_env,
            device=args.device,
            n_steps=n_steps,
            learning_rate=lr,
            tensorboard_log=str(args.out),
            seed=args.seed,
            verbose=1,
        )
        prepare_finetune(model, args.reset_critic, args.init_log_std)
        print(f"Fine-tuning from {args.init_from} (lr={lr}, reset_critic={args.reset_critic}, "
              f"init_log_std={args.init_log_std})")
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            n_steps=n_steps,
            batch_size=256,
            n_epochs=10,
            learning_rate=lr,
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
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    # reset_num_timesteps=True so the fine-tune's step axis starts at 0, like scratch.
    model.learn(total_timesteps=args.timesteps, callback=eval_cb, tb_log_name=run_dir.name,
                reset_num_timesteps=True)
    model.save(run_dir / "final_model")
    print(f"\nSaved models to {run_dir}  (best_model.zip, final_model.zip)")


if __name__ == "__main__":
    main()
