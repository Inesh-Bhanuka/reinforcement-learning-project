from gymnasium.envs.registration import register

from quadrl.envs.hover_env import HoverEnv
from quadrl.envs.waypoint_env import WaypointEnv

register(id="quadrl/Hover-v0", entry_point="quadrl.envs.hover_env:HoverEnv")
register(id="quadrl/Waypoint-v0", entry_point="quadrl.envs.waypoint_env:WaypointEnv")

__all__ = ["HoverEnv", "WaypointEnv"]
