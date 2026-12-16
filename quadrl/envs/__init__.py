from gymnasium.envs.registration import register

from quadrl.envs.hover_env import HoverEnv
from quadrl.envs.waypoint_env import WaypointEnv
from quadrl.envs.robust_env import RobustHoverEnv, RobustWaypointEnv
from quadrl.envs.gate_race_env import TRACKS, GateRaceEnv

register(id="quadrl/Hover-v0", entry_point="quadrl.envs.hover_env:HoverEnv")
register(id="quadrl/Waypoint-v0", entry_point="quadrl.envs.waypoint_env:WaypointEnv")
register(id="quadrl/RobustHover-v0", entry_point="quadrl.envs.robust_env:RobustHoverEnv")
register(id="quadrl/RobustWaypoint-v0", entry_point="quadrl.envs.robust_env:RobustWaypointEnv")
register(id="quadrl/GateRace-v0", entry_point="quadrl.envs.gate_race_env:GateRaceEnv")

__all__ = ["HoverEnv", "WaypointEnv", "RobustHoverEnv", "RobustWaypointEnv", "GateRaceEnv", "TRACKS"]
