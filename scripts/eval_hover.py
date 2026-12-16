"""Roll out a trained hover policy and report tracking error.

python scripts/eval_hover.py results/<run>/best_model.zip --gui
"""

from __future__ import annotations

import argparse

import numpy as np
from stable_baselines3 import PPO

from quadrl.envs import HoverEnv


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="path to a saved PPO .zip")
    p.add_argument("--episodes", type=int, default=5, help="episodes (seeds 0..N-1)")
    p.add_argument("--gui", action="store_true", help="open the PyBullet viewer")
    args = p.parse_args(argv)

    env = HoverEnv(gui=args.gui)
    model = PPO.load(args.model, device="cpu")

    for ep in range(args.episodes):
        obs, info = env.reset(seed=ep)
        done, ep_ret, dists = False, 0.0, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += reward
            dists.append(info["dist_to_target"])
            done = terminated or truncated
        last_sec = dists[-env.CTRL_FREQ :]
        print(
            f"episode {ep}: return={ep_ret:7.1f}  final dist={dists[-1]:.3f} m  "
            f"mean dist (last 1 s)={np.mean(last_sec):.3f} m  crashed={terminated}"
        )
    env.close()


if __name__ == "__main__":
    main()
