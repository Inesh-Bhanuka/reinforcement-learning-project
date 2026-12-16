"""Classical PID baseline: gym-pybullet-drones' cascaded DSL PID controller.

``PIDController`` implements the :class:`quadrl.rollout.Controller` protocol, so
it can be rolled out with :func:`quadrl.rollout.run_episode` exactly like the PPO
policy. Each step it

1. reads the drone's full state and the env's *current* ``TARGET_POS`` (so it
   also tracks a moving target, e.g. in a waypoint env),
2. asks ``DSLPIDControl`` for the four motor RPMs, and
3. converts them to the env's normalised action ``a = (rpm / HOVER_RPM - 1) / s``
   (the inverse of HoverEnv's ``rpm = HOVER_RPM * (1 + s a)``, with ``s = env.ACTION_SCALE``,
   0.05 by default).

Control authority
-----------------
The RL action space only spans +/-5% around hover RPM (about +/-10% thrust).
Two settings are provided:

* ``clip=True`` (default): the PID output is clipped to ``[-1, 1]``, i.e. the
  PID gets exactly the same authority as the RL agent. This is the fair
  comparison. The stock DSL gains are tuned for full authority: fed a 1 m
  position error they ask for a steep tilt, the clipped motors cannot hold
  altitude or attitude, and the drone flips (nearly every episode). So in
  this mode the setpoint is rate-limited by a simple reference governor: the
  PID is given a "carrot" at most ``max_setpoint_dist`` (default 0.1 m) from
  the drone, on the line to the real target. This is the same trick the
  library's own ``ActionType.PID`` uses (``_calculateNextStep``). Pass
  ``max_setpoint_dist=None`` to see the naive clipped PID.
* ``clip=False``: the PID may command anything from 0 to ``MAX_RPM``. The
  stock HoverEnv declares a ``[-1, 1]`` action space, so this mode must be
  paired with an env built by :func:`full_authority` (or
  :class:`FullAuthorityHoverEnv`), which widens the action space to the
  motors' physical range and clips RPMs to ``[0, MAX_RPM]``.

The controller is *not* told about model mismatch: DSLPIDControl takes the
nominal mass and thrust coefficient from the URDF, so under mass
randomisation it relies on its integral term, like a real flight controller.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel
from gymnasium import spaces

from quadrl.envs import HoverEnv

__all__ = [
    "RPM_SCALE",
    "FullAuthorityHoverEnv",
    "FullAuthorityMixin",
    "PIDController",
    "full_authority",
    "rpm_to_action",
]

# Type checkers see the mixin as a HoverEnv (for the simulator attributes it uses);
# at runtime it is a plain mixin.
if TYPE_CHECKING:
    _EnvBase = HoverEnv
else:
    _EnvBase = object

#: HoverEnv's default action scale: rpm = HOVER_RPM * (1 + RPM_SCALE * a).
RPM_SCALE = 0.05


def rpm_to_action(rpm: np.ndarray, hover_rpm: float, scale: float = RPM_SCALE) -> np.ndarray:
    """Map motor RPMs to HoverEnv's normalised action (inverse of its RPM mapping).

    ``scale`` is the env's ``ACTION_SCALE`` (0.05 for HoverEnv, wider for RobustHoverEnv).
    """
    return (np.asarray(rpm, dtype=float) / hover_rpm - 1.0) / scale


class PIDController:
    """DSLPIDControl wrapped as a :class:`quadrl.rollout.Controller`."""

    def __init__(
        self,
        clip: bool = True,
        max_setpoint_dist: float | Literal["auto"] | None = "auto",
        drone_model: DroneModel = DroneModel.CF2X,
        name: str | None = None,
    ):
        """
        Args:
            clip: clip to the env's action band, i.e. the same authority as the RL agent
                (+/-5% RPM in HoverEnv, +/-``ACTION_SCALE`` in envs built with a wider one).
            max_setpoint_dist: reference-governor radius [m]; ``None`` disables it.
                ``"auto"`` (default) means 0.1 m when ``clip`` is set and ``None`` otherwise.
            drone_model: CF2X or CF2P (what DSLPIDControl supports).
            name: label used in trajectories and plots.
        """
        self.clip = clip
        if max_setpoint_dist == "auto":
            max_setpoint_dist = 0.1 if clip else None
        elif isinstance(max_setpoint_dist, str):
            raise ValueError(f"max_setpoint_dist must be a number, None or 'auto', got {max_setpoint_dist!r}")
        self.max_setpoint_dist: float | None = max_setpoint_dist
        self.pid = DSLPIDControl(drone_model=drone_model)
        self.name = name or ("PID" if clip else "PID (full authority)")

    def _setpoint(self, pos: np.ndarray, target: np.ndarray) -> np.ndarray:
        if self.max_setpoint_dist is None:
            return target
        err = target - pos
        dist = float(np.linalg.norm(err))
        if dist <= self.max_setpoint_dist:
            return target
        return pos + err * (self.max_setpoint_dist / dist)

    def reset(self) -> None:
        self.pid.reset()

    def act(self, obs: np.ndarray, env: Any) -> np.ndarray:
        if not self.clip and not getattr(env, "FULL_AUTHORITY", False):
            raise ValueError(
                "PIDController(clip=False) needs an env built with full_authority(); "
                "the stock HoverEnv only allows +/-5% RPM."
            )
        s = env._getDroneStateVector(0)
        rpm, _, _ = self.pid.computeControl(
            control_timestep=env.CTRL_TIMESTEP,
            cur_pos=s[0:3],
            cur_quat=s[3:7],
            cur_vel=s[10:13],
            cur_ang_vel=s[13:16],
            target_pos=self._setpoint(s[0:3], np.asarray(env.TARGET_POS, dtype=float)),
        )
        action = rpm_to_action(rpm, env.HOVER_RPM, getattr(env, "ACTION_SCALE", RPM_SCALE))
        if self.clip:
            action = np.clip(action, -1.0, 1.0)
        return action.reshape(1, 4).astype(np.float32)


# --------------------------------------------------------------------------- full-authority envs
class FullAuthorityMixin(_EnvBase):
    """Lets the normalised action reach the motors' full range ``[0, MAX_RPM]``.

    The action keeps the env's units (multiples of ``ACTION_SCALE`` x hover RPM, 5% in
    HoverEnv) so actions stay comparable across controllers; only the bounds widen,
    from ``[-1, 1]`` to ``[-1/s, (MAX_RPM / HOVER_RPM - 1) / s]`` (about ``[-20, 10]``
    for a CF2X with s = 0.05). The env's own ``_preprocessAction`` already clips
    RPMs to ``[0, MAX_RPM]``.
    """

    FULL_AUTHORITY = True
    action_space: spaces.Box

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        scale = getattr(self, "ACTION_SCALE", RPM_SCALE)
        lo = -1.0 / scale
        hi = float(rpm_to_action(self.MAX_RPM, self.HOVER_RPM, scale))
        shape = self.action_space.shape
        self.action_space = spaces.Box(low=lo, high=hi, shape=shape, dtype=np.float32)


def full_authority(env_cls: type) -> type:
    """Return a subclass of ``env_cls`` (HoverEnv or any subclass) with full motor authority."""
    if getattr(env_cls, "FULL_AUTHORITY", False):
        return env_cls
    return type(f"FullAuthority{env_cls.__name__}", (FullAuthorityMixin, env_cls), {})


#: HoverEnv with full motor authority, for ``PIDController(clip=False)``.
FullAuthorityHoverEnv = full_authority(HoverEnv)
