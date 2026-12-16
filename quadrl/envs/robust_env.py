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

Optional smoothness / precision shaping (``SmoothnessMixin``, ``smooth_weights``)
---------------------------------------------------------------------------------
``smooth_weights=None`` (the default) leaves the reward exactly as in HoverEnv /
WaypointEnv, so the Phase 3 models and results reproduce. With a
:class:`SmoothWeights` (e.g. ``SMOOTH_PRESET``, used by ``train_robust.py --smooth``)
these terms are *added* to the base reward every control step::

    u_t   = ACTION_SCALE * a_t                       # command, as a fraction of hover RPM
    r    -= rate      * ||u_t - u_{t-1}||_2           # action rate
    r    -= jerk      * ||u_t - 2 u_{t-1} + u_{t-2}||_2  # second difference ("jerk")
    r    -= tilt      * (|roll| + |pitch|)             # [rad], on top of HoverEnv's 0.1
    r    -= spin      * ||omega||                      # [rad/s], on top of HoverEnv's 0.01
    r    += precision * exp(-dist / precision_scale)   # sharp bonus within a few cm of the target

The action terms are in physical units (fraction of hover RPM), so the same weights
mean the same thing at any ``action_scale``. Both read only the commanded actions,
which the observation's action buffer already contains, so the reward stays a
function of the observed history (no hidden filter state). ``smooth_scale`` (set with
``set_smooth_scale``, e.g. by a training curriculum) multiplies all five terms.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from gymnasium import spaces

from quadrl.envs.hover_env import HoverEnv
from quadrl.envs.waypoint_env import WaypointEnv

__all__ = [
    "ROBUST_ACTION_SCALE",
    "ROBUST_CTRL_FREQ",
    "SMOOTH_PRESET",
    "ErrorIntegralMixin",
    "RobustHoverEnv",
    "RobustWaypointEnv",
    "SmoothWeights",
    "SmoothnessMixin",
]

# Type checkers see the mixins as HoverEnvs (for the simulator attributes they use);
# at runtime they are plain mixins.
if TYPE_CHECKING:
    _EnvBase = HoverEnv
else:
    _EnvBase = object

#: Phase 3 defaults.
ROBUST_ACTION_SCALE = 0.25
ROBUST_CTRL_FREQ = 48


@dataclass(frozen=True)
class SmoothWeights:
    """Weights of the optional smoothness / precision reward terms (see the module docstring)."""

    rate: float = 0.0  # per unit ||delta u||, u = fraction of hover RPM
    jerk: float = 0.0  # per unit ||second difference of u||
    tilt: float = 0.0  # extra, per rad of |roll| + |pitch|
    spin: float = 0.0  # extra, per rad/s of ||body rate||
    precision: float = 0.0  # bonus at the target
    precision_scale: float = 0.03  # m, decay length of the precision bonus


#: Shaping used for ``models/hover_smooth_ppo.zip`` (see docs/smoothness_notes.md). For the Phase 3
#: robust policy (mean |delta u| ~ 20% hover RPM per step) the rate + jerk terms cost ~0.5-1 per step,
#: about as much as the distance reward; a policy that moves the motors by ~1% per step pays ~0.03.
SMOOTH_PRESET = SmoothWeights(rate=1.0, jerk=0.5, tilt=0.1, spin=0.01, precision=0.5, precision_scale=0.03)


class ErrorIntegralMixin(_EnvBase):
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
    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        self.err_integral = np.zeros(3)
        self._err_hist.clear()
        self._last_target = None
        self._integrate_pending = False
        return super().reset(seed=seed, options=options)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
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
        # Exact equality first: the target is unchanged on almost every step and allclose is slow.
        last = self._last_target
        if last is not None and not ((target == last).all() or np.allclose(target, last)):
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
        base: dict[str, Any] = getattr(super(), "trajectory_extras", dict)()
        return {**base, "action_scale": self.ACTION_SCALE, "integral_obs": self.INTEGRAL_OBS}


class SmoothnessMixin(_EnvBase):
    """Adds the optional :class:`SmoothWeights` terms to the env's reward (off by default)."""

    def __init__(self, *args, smooth_weights: SmoothWeights | None = None, smooth_scale: float = 1.0, **kwargs):
        self.SMOOTH_WEIGHTS = smooth_weights
        self.smooth_scale = float(smooth_scale)
        super().__init__(*args, **kwargs)

    def set_smooth_scale(self, scale: float) -> None:
        """Multiply all shaping terms by ``scale`` (used to ramp them in during training)."""
        self.smooth_scale = float(scale)

    def smooth_terms(self) -> dict:
        """The shaping terms of the current step (signed, already weighted, before ``smooth_scale``)."""
        w = self.SMOOTH_WEIGHTS
        if w is None:
            return {}
        buf = self.action_buffer
        u = [self.ACTION_SCALE * np.asarray(buf[-k], dtype=float).reshape(-1) for k in (1, 2, 3)]
        s = self._getDroneStateVector(0)
        pos, rpy, ang_vel = s[0:3], s[7:10], s[13:16]
        dist = float(np.linalg.norm(np.asarray(self.TARGET_POS) - pos))
        return {
            "rate": -w.rate * float(np.linalg.norm(u[0] - u[1])),
            "jerk": -w.jerk * float(np.linalg.norm(u[0] - 2 * u[1] + u[2])),
            "tilt": -w.tilt * float(abs(rpy[0]) + abs(rpy[1])),
            "spin": -w.spin * float(np.linalg.norm(ang_vel)),
            "precision": w.precision * float(np.exp(-dist / w.precision_scale)),
        }

    def _computeReward(self) -> float:
        r = super()._computeReward()
        if self.SMOOTH_WEIGHTS is None:
            return r
        return float(r + self.smooth_scale * sum(self.smooth_terms().values()))

    def trajectory_extras(self) -> dict:
        base: dict[str, Any] = getattr(super(), "trajectory_extras", dict)()
        w = self.SMOOTH_WEIGHTS
        return {**base, "smooth_weights": None if w is None else asdict(w)}


class RobustHoverEnv(SmoothnessMixin, ErrorIntegralMixin, HoverEnv):
    """HoverEnv with +/-25% RPM authority, 48 Hz control and an error-integral observation."""

    def __init__(self, *args, action_scale: float = ROBUST_ACTION_SCALE, ctrl_freq: int = ROBUST_CTRL_FREQ, **kwargs):
        super().__init__(*args, action_scale=action_scale, ctrl_freq=ctrl_freq, **kwargs)


class RobustWaypointEnv(SmoothnessMixin, ErrorIntegralMixin, WaypointEnv):
    """WaypointEnv with the same additions as :class:`RobustHoverEnv`."""

    def __init__(self, *args, action_scale: float = ROBUST_ACTION_SCALE, ctrl_freq: int = ROBUST_CTRL_FREQ, **kwargs):
        super().__init__(*args, action_scale=action_scale, ctrl_freq=ctrl_freq, **kwargs)
