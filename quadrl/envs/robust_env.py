"""Phase 3 envs for robust control: wider motor authority + error-integral observation.

``RobustHoverEnv`` / ``RobustWaypointEnv`` differ from ``HoverEnv`` /
``WaypointEnv`` in three ways (rewards and termination are unchanged):

* **Wider action authority** (``action_scale=0.25``): ``rpm = HOVER_RPM * (1 + 0.25 a)``,
  i.e. 0.75-1.25x hover RPM or 0.56-1.56x hover thrust (thrust ~ rpm^2). That
  covers a 1.2x mass with ~30% thrust to spare for attitude control and stays
  well inside the CF2X's MAX_RPM (1.5x hover RPM). HoverEnv's +/-5% (0.90-1.10x
  thrust) cannot hold altitude beyond about +/-10% mass.
* **Error integral in the observation**: a leaky, clipped integral of the
  target-relative position error,

      I <- exp(-dt / integral_tau) * I + dt * clip(p - p_target, -error_clip, error_clip)

  appended (divided by its bound ``error_clip * integral_tau``, so each entry lies
  in [-1, 1]) after HoverEnv's observation. A memoryless MLP policy can then act
  like a PI controller and cancel a steady disturbance (wind, mass error), which a
  pure state-feedback policy cannot: its hover error must grow with the
  disturbance. The leak (default 4 s) keeps the state bounded and lets it forget
  old disturbances; clipping the error stops windup during large approaches.
  Optionally ``error_history=k`` also appends the last ``k`` position errors.
* **48 Hz control** (``ctrl_freq=48``, 5 physics steps per control step instead of 8
  at 30 Hz). This roughly halves the controller's own sample-and-hold latency
  (21 ms instead of 33 ms), which matters once motor lag / delay is modelled.

The integral is reset to zero every episode. When the target jumps (a new waypoint),
it is multiplied by ``integral_keep_on_target_change`` (default 0: reset; 1 keeps the
wind estimate across waypoints).

Observation layout (one row): HoverEnv's ``[rel_pos(3), rpy(3), vel(3), ang_vel(3),
action buffer (ctrl_freq // 2 x 4)]`` followed by ``[integral(3), errors(3k)]``.
At the defaults that is 12 + 24*4 + 3 = 111 entries.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from gymnasium import spaces

from quadrl.envs.hover_env import HoverEnv
from quadrl.envs.waypoint_env import WaypointEnv

#: Phase 3 defaults.
ROBUST_ACTION_SCALE = 0.25
ROBUST_CTRL_FREQ = 48


class ErrorIntegralMixin:
    """Appends a leaky integral (and optionally a short history) of the position error to the obs."""

    def __init__(
        self,
        *args,
        integral_obs: bool = True,
        integral_tau: float = 4.0,
        error_clip: float = 0.2,
        error_history: int = 0,
        integral_keep_on_target_change: float = 0.0,
        **kwargs,
    ):
        self.INTEGRAL_OBS = bool(integral_obs)
        self.INTEGRAL_TAU = float(integral_tau)
        self.ERROR_CLIP = float(error_clip)
        self.ERROR_HISTORY = int(error_history)
        self.INTEGRAL_KEEP = float(integral_keep_on_target_change)
        self.err_integral = np.zeros(3)
        self._err_hist: deque = deque(maxlen=max(self.ERROR_HISTORY, 1))
        self._last_target: np.ndarray | None = None
        self._integrate_pending = False
        super().__init__(*args, **kwargs)

    @property
    def extra_obs_dim(self) -> int:
        return 3 * int(self.INTEGRAL_OBS) + 3 * self.ERROR_HISTORY

    # ------------------------------------------------------------------ hooks
    def reset(self, seed: int | None = None, options: dict | None = None):
        self.err_integral = np.zeros(3)
        self._err_hist.clear()
        self._last_target = None
        self._integrate_pending = False
        return super().reset(seed=seed, options=options)

    def step(self, action):
        self._integrate_pending = True  # update the integral once, in this step's _computeObs
        return super().step(action)

    def _observationSpace(self):
        space = super()._observationSpace()
        n = self.extra_obs_dim
        if n == 0:
            return space
        low = np.hstack([space.low, np.full((space.shape[0], n), -np.inf, dtype=np.float32)])
        high = np.hstack([space.high, np.full((space.shape[0], n), np.inf, dtype=np.float32)])
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def _computeObs(self):
        obs = super()._computeObs()  # target-relative; waypoint envs update TARGET_POS in here first
        err = np.asarray(obs[0, 0:3], dtype=float)
        target = np.asarray(self.TARGET_POS, dtype=float)
        if self._last_target is not None and not np.allclose(target, self._last_target):
            self.err_integral = self.err_integral * self.INTEGRAL_KEEP
            self._err_hist.clear()
        self._last_target = target.copy()
        if self._integrate_pending:
            self._integrate_pending = False
            dt = self.CTRL_TIMESTEP
            e = np.clip(err, -self.ERROR_CLIP, self.ERROR_CLIP)
            self.err_integral = np.exp(-dt / self.INTEGRAL_TAU) * self.err_integral + dt * e
        if self.extra_obs_dim == 0:
            return obs
        extra = []
        if self.INTEGRAL_OBS:
            extra.append(self.err_integral / (self.ERROR_CLIP * self.INTEGRAL_TAU))
        if self.ERROR_HISTORY:
            self._err_hist.append(err)
            hist = list(self._err_hist)
            hist = [hist[0]] * (self.ERROR_HISTORY - len(hist)) + hist  # pad with the oldest
            extra.extend(hist)
        return np.hstack([obs, np.concatenate(extra).reshape(1, -1)]).astype(np.float32)

    def trajectory_extras(self) -> dict:
        base = getattr(super(), "trajectory_extras", lambda: {})()
        return {**base, "action_scale": self.ACTION_SCALE, "integral_obs": self.INTEGRAL_OBS}


class RobustHoverEnv(ErrorIntegralMixin, HoverEnv):
    """HoverEnv with +/-25% RPM authority, 48 Hz control and an error-integral observation."""

    def __init__(self, *args, action_scale: float = ROBUST_ACTION_SCALE, ctrl_freq: int = ROBUST_CTRL_FREQ, **kwargs):
        super().__init__(*args, action_scale=action_scale, ctrl_freq=ctrl_freq, **kwargs)


class RobustWaypointEnv(ErrorIntegralMixin, WaypointEnv):
    """WaypointEnv with the same additions as :class:`RobustHoverEnv`."""

    def __init__(self, *args, action_scale: float = ROBUST_ACTION_SCALE, ctrl_freq: int = ROBUST_CTRL_FREQ, **kwargs):
        super().__init__(*args, action_scale=action_scale, ctrl_freq=ctrl_freq, **kwargs)
