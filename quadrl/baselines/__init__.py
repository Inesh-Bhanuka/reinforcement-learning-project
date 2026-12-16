"""Classical control baselines to compare the RL policies against.

* :class:`PIDController`: gym-pybullet-drones' cascaded DSL PID for hover / waypoints,
  clipped to the RL action band (with a reference governor) or with full motor authority.
* :class:`RacePIDController`: a pure-pursuit PID gate racer; ``PID_BEST`` holds the
  tuned settings from ``docs/racing_notes.md``.
"""

from quadrl.baselines.pid import FullAuthorityHoverEnv, PIDController, full_authority, rpm_to_action
from quadrl.baselines.race_pid import PID_BEST, RacePIDController

__all__ = [
    "PID_BEST",
    "FullAuthorityHoverEnv",
    "PIDController",
    "RacePIDController",
    "full_authority",
    "rpm_to_action",
]
