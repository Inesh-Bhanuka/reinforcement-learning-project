"""Gymnasium environments for the quadcopter tasks (all single-drone, gym-pybullet-drones based).

=====================  ==============================================================
``HoverEnv``           reach and hold a target point (Phase 1)
``WaypointEnv``        fly a random course of waypoints, same observation as hover
``RobustHoverEnv``     hover with +/-25% RPM, 48 Hz control and an error-integral input
``RobustWaypointEnv``  waypoints with the same robust additions (Phase 3)
``GateRaceEnv``        race laps through square gates on a named track (Phase 2)
=====================  ==============================================================

Importing this package also registers them with Gymnasium (``quadrl/Hover-v0`` etc.).
"""

from gymnasium.envs.registration import register

from quadrl.envs.gate_race_env import TRACKS, GateRaceEnv
from quadrl.envs.hover_env import HoverEnv
from quadrl.envs.robust_env import RobustHoverEnv, RobustWaypointEnv
from quadrl.envs.waypoint_env import WaypointEnv

register(id="quadrl/Hover-v0", entry_point="quadrl.envs.hover_env:HoverEnv")
register(id="quadrl/Waypoint-v0", entry_point="quadrl.envs.waypoint_env:WaypointEnv")
register(id="quadrl/RobustHover-v0", entry_point="quadrl.envs.robust_env:RobustHoverEnv")
register(id="quadrl/RobustWaypoint-v0", entry_point="quadrl.envs.robust_env:RobustWaypointEnv")
register(id="quadrl/GateRace-v0", entry_point="quadrl.envs.gate_race_env:GateRaceEnv")

__all__ = ["HoverEnv", "WaypointEnv", "RobustHoverEnv", "RobustWaypointEnv", "GateRaceEnv", "TRACKS"]
