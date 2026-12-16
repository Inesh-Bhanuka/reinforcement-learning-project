from gymnasium.envs.registration import register

from quadrl.envs.hover_env import HoverEnv

register(id="quadrl/Hover-v0", entry_point="quadrl.envs.hover_env:HoverEnv")

__all__ = ["HoverEnv"]
