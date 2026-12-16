"""Domain randomisation for HoverEnv and any subclass of it.

The perturbations model the gap between the simulator and a real Crazyflie:

* **mass scale**: payload / battery variation. The body's mass (and, with
  ``scale_inertia``, its inertia, assuming uniform density) is changed in
  PyBullet with ``p.changeDynamics`` after every reset. Nothing the
  *controller* sees is changed: the env still maps actions around the nominal
  ``HOVER_RPM`` and the PID still uses the URDF mass, so both have to cope with
  the mismatch the way a real flight controller would.
* **wind**: a constant horizontal force plus gusts (an Ornstein-Uhlenbeck
  process, i.e. low-pass-filtered noise with standard deviation ``gust_std``
  and correlation time ``gust_tau``), applied at the centre of mass in the
  world frame.
* **motor dynamics** (Phase 3), at *physics-step* resolution (1/240 s = 4.2 ms):

  - ``motor_delay_phys``: a pure transport delay of ``N`` physics steps
    (communication / ESC latency);
  - ``motor_tau``: a first-order lag on each rotor's speed,
    ``rpm += (rpm_cmd - rpm) * (1 - exp(-dt / tau))`` every physics step. Real
    Crazyflie motors spin up with a time constant of roughly 20-30 ms.

  Delay is applied first, then the lag. Both run inside ``_physics``, so they
  see every physics step rather than every (33 ms) control step.
* **motor delay in control steps** (``motor_delay_steps``, Phase 1, kept for
  backwards compatibility): the motors execute the RPM command from ``N``
  *control* steps ago. At 30 Hz that is 33 ms per step, too coarse to model a
  real motor (a single step already destabilised every controller).
* **motor efficiency**: each motor's thrust (and drag torque) is scaled by a
  factor drawn per episode (e.g. +/-5%), i.e. a thrust-coefficient error plus
  motor-to-motor spread; applied as ``rpm * sqrt(eff)`` before the motor model.
* **observation noise**: zero-mean Gaussian noise on the 12 kinematic entries
  of the observation (position, attitude, velocity, body rates), with
  standard deviations ``obs_noise * OBS_NOISE_STD`` (5 mm, 0.01 rad, 2 cm/s,
  0.05 rad/s at ``obs_noise=1``). Controllers that read the true state (the
  PID) are not affected.

The observation's action history always shows what was *commanded*.

How it hooks into the simulator
-------------------------------
``BaseAviary.step`` runs ``PYB_STEPS_PER_CTRL`` physics steps per env step
(8 at 240 Hz physics / 30 Hz control), calling ``self._physics(rpm, i)`` before
each ``p.stepSimulation``. PyBullet clears external forces after every
``stepSimulation``, so a force applied once per *env* step would only act for
1/8 of the time. The mixin therefore overrides ``_physics``: it calls the
original motor model and then adds the wind force, once per *physics* step.
The gust process is advanced in the same place, with the physics timestep.
(Only the PyBullet physics modes call ``_physics``; ``Physics.DYN`` with wind
raises ``NotImplementedError``.)

Mass is applied in ``_housekeeping``, which ``BaseAviary.reset`` calls right
after it reloads the drone URDF; the control-step motor delay wraps
``_preprocessAction``; observation noise wraps ``_computeObs``.

Usage
-----
The mixin works with any HoverEnv subclass (waypoints, gates, the
full-authority env of the PID baseline) without touching their source::

    from quadrl.envs import HoverEnv
    from quadrl.randomization import RandomizationConfig, randomized

    Env = randomized(HoverEnv)                       # or RandomizedHoverEnv
    env = Env(randomization=RandomizationConfig(mass_scale=(0.8, 1.2),
                                                 wind_accel=(0.0, 1.0),
                                                 gust_std_accel=0.3,
                                                 motor_delay_steps=(0, 2)))
    obs, info = env.reset(seed=3)                    # same seed -> same perturbations
    env.dr_params                                    # what was sampled this episode

Parameters are sampled once per episode from ``RandomizationConfig``'s ranges.
They are drawn from a generator seeded by ``reset(seed=...)`` (independent of
the start-position generator), so a seed fully determines the perturbation,
including the gust sequence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pybullet as p
from gym_pybullet_drones.utils.enums import Physics

from quadrl.envs import HoverEnv

__all__ = [
    "OBS_NOISE_STD",
    "RACE_DR",
    "ROBUST_TRAIN_CONFIG",
    "EpisodeParams",
    "RandomizationConfig",
    "RandomizationMixin",
    "RandomizedHoverEnv",
    "randomized",
    "sample_params",
]

# Type checkers see the mixin as a HoverEnv (for the simulator attributes it uses);
# at runtime it is a plain mixin.
if TYPE_CHECKING:
    _EnvBase = HoverEnv
else:
    _EnvBase = object

#: Salt mixed into the reset seed so randomisation draws don't correlate with start positions.
_SEED_SALT = 0x5EED


@dataclass(frozen=True)
class RandomizationConfig:
    """Per-episode sampling ranges. ``(lo, hi)`` tuples are sampled uniformly; use
    ``(x, x)`` for a fixed value. The defaults are the nominal (unperturbed) system.

    Wind and gusts are given as *accelerations* (m/s^2, i.e. force / nominal mass),
    which is easier to reason about than Newtons on a 27 g drone: 1 m/s^2 on a
    Crazyflie is 0.027 N, and is held by a steady tilt of about atan(1/9.8) = 5.8 deg.
    """

    mass_scale: tuple[float, float] = (1.0, 1.0)
    scale_inertia: bool = True
    wind_accel: tuple[float, float] = (0.0, 0.0)
    wind_heading: tuple[float, float] = (0.0, 2 * np.pi)  # rad, horizontal direction the wind blows towards
    gust_std_accel: float = 0.0
    gust_tau: float = 0.5  # s, correlation time of the gusts
    motor_delay_steps: tuple[int, int] = (0, 0)  # inclusive range, in control steps (Phase 1 model)
    motor_delay_phys: tuple[int, int] = (0, 0)  # inclusive range, in physics steps (4.2 ms at 240 Hz)
    motor_tau: tuple[float, float] = (0.0, 0.0)  # s, first-order motor time constant (0 = instant)
    motor_efficiency: tuple[float, float] = (1.0, 1.0)  # per-motor thrust factor, drawn per motor
    obs_noise: float = 0.0  # multiplier on OBS_NOISE_STD (0 = noise-free observations)

    def scaled(self, level: float) -> RandomizationConfig:
        """Shrink every range towards nominal by ``level`` in [0, 1] (curriculum helper)."""

        def lerp(rng, nominal):
            return (nominal + level * (rng[0] - nominal), nominal + level * (rng[1] - nominal))

        return replace(
            self,
            mass_scale=lerp(self.mass_scale, 1.0),
            wind_accel=lerp(self.wind_accel, 0.0),
            gust_std_accel=level * self.gust_std_accel,
            motor_delay_phys=(
                int(round(level * self.motor_delay_phys[0])),
                int(round(level * self.motor_delay_phys[1])),
            ),
            motor_tau=lerp(self.motor_tau, 0.0),
            motor_efficiency=lerp(self.motor_efficiency, 1.0),
            obs_noise=level * self.obs_noise,
        )


#: Per-entry std of the observation noise at ``obs_noise=1``: position [m], roll/pitch/yaw [rad],
#: velocity [m/s], body rates [rad/s] (the 12 kinematic entries of the observation).
OBS_NOISE_STD = np.repeat([0.005, 0.01, 0.02, 0.05], 3)

#: Gusts blow horizontally: mask applied to the 3-D noise of the gust process.
_HORIZONTAL = np.array([1.0, 1.0, 0.0])


#: Training distribution of the Phase 3 robust hover policy (see docs/phase3_notes.md).
ROBUST_TRAIN_CONFIG = RandomizationConfig(
    mass_scale=(0.8, 1.2),
    wind_accel=(0.0, 1.5),
    gust_std_accel=0.2,
    gust_tau=0.5,
    motor_delay_phys=(0, 4),
    motor_tau=(0.0, 0.05),
    motor_efficiency=(0.95, 1.05),
    obs_noise=1.0,
)

#: Mild randomisation used to train and stress-test the gate racer (Phase 2, docs/racing_notes.md):
#: mass +/-10%, wind <= 0.5 m/s^2 + gusts, motor lag <= 30 ms, delay <= 8 ms, half the sensor noise.
RACE_DR = RandomizationConfig(
    mass_scale=(0.9, 1.1),
    wind_accel=(0.0, 0.5),
    gust_std_accel=0.1,
    motor_delay_phys=(0, 2),
    motor_tau=(0.0, 0.03),
    motor_efficiency=(0.97, 1.03),
    obs_noise=0.5,
)


@dataclass
class EpisodeParams:
    """The perturbation drawn for one episode."""

    mass_scale: float = 1.0
    wind_force: np.ndarray = field(default_factory=lambda: np.zeros(3))  # N, world frame
    gust_std: float = 0.0  # N
    motor_delay_steps: int = 0
    motor_delay_phys: int = 0
    motor_tau: float = 0.0  # s
    motor_efficiency: np.ndarray = field(default_factory=lambda: np.ones(4))
    obs_noise: float = 0.0
    wind_accel: float = 0.0  # m/s^2, magnitude of the constant part (for reporting)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["wind_force"] = [float(x) for x in self.wind_force]
        d["motor_efficiency"] = [float(x) for x in self.motor_efficiency]
        return d


def sample_params(cfg: RandomizationConfig, rng: np.random.Generator, nominal_mass: float) -> EpisodeParams:
    """Draw one episode's perturbation from ``cfg``."""
    mass_scale = float(rng.uniform(*cfg.mass_scale))
    wind_mag = float(rng.uniform(*cfg.wind_accel)) * nominal_mass
    heading = float(rng.uniform(*cfg.wind_heading))
    wind = np.array([np.cos(heading), np.sin(heading), 0.0]) * wind_mag
    delay = int(rng.integers(cfg.motor_delay_steps[0], cfg.motor_delay_steps[1] + 1))
    # Phase 3 draws come after the Phase 1 ones, so old configs still sample the same values.
    delay_phys = int(rng.integers(cfg.motor_delay_phys[0], cfg.motor_delay_phys[1] + 1))
    tau = float(rng.uniform(*cfg.motor_tau))
    eff = rng.uniform(*cfg.motor_efficiency, size=4)
    return EpisodeParams(
        mass_scale,
        wind,
        cfg.gust_std_accel * nominal_mass,
        delay,
        delay_phys,
        tau,
        eff,
        float(cfg.obs_noise),
        wind_mag / nominal_mass,
    )


class RandomizationMixin(_EnvBase):
    """Adds mass, wind/gust, motor-dynamics and sensor-noise perturbations to a HoverEnv (sub)class.

    Put it *before* the env class in the bases (``randomized()`` does this). Extra
    constructor argument: ``randomization: RandomizationConfig``.
    """

    def __init__(self, *args, randomization: RandomizationConfig | None = None, **kwargs):
        self.randomization = randomization or RandomizationConfig()
        self._dr_rng = np.random.default_rng()
        self.dr_params = EpisodeParams()
        self._gust = np.zeros(3)
        self._rpm_queue: deque = deque()
        self._phys_queue: deque = deque()
        self._motor_rpm: np.ndarray | None = None
        super().__init__(*args, **kwargs)  # calls _housekeeping() with nominal params

    def set_randomization(self, cfg: RandomizationConfig) -> None:
        """Change the sampling ranges (takes effect at the next reset); used for curricula."""
        self.randomization = cfg

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._dr_rng = np.random.default_rng((seed, _SEED_SALT))
        self.dr_params = sample_params(self.randomization, self._dr_rng, self.M)
        if self.PHYSICS == Physics.DYN and (self.dr_params.wind_force.any() or self.dr_params.gust_std > 0):
            raise NotImplementedError("wind is applied in _physics(), which Physics.DYN does not call")
        self._gust = np.zeros(3)
        self._rpm_queue = deque()
        self._phys_queue = deque()
        self._motor_rpm = None
        return super().reset(seed=seed, options=options)

    def _housekeeping(self):
        super()._housekeeping()  # reloads the drone URDF with nominal mass
        scale = self.dr_params.mass_scale
        if scale == 1.0:
            return
        for drone_id in self.DRONE_IDS:
            info = p.getDynamicsInfo(drone_id, -1, physicsClientId=self.CLIENT)
            kwargs = {"mass": self.M * scale}
            if self.randomization.scale_inertia:
                kwargs["localInertiaDiagonal"] = [scale * j for j in info[2]]
            p.changeDynamics(drone_id, -1, physicsClientId=self.CLIENT, **kwargs)

    # ------------------------------------------------------------ motor delay
    def _preprocessAction(self, action):
        rpm = super()._preprocessAction(action)
        delay = self.dr_params.motor_delay_steps
        if delay == 0:
            return rpm
        if not self._rpm_queue:  # before the first command the motors idle at hover RPM
            self._rpm_queue.extend(np.full_like(rpm, self.HOVER_RPM) for _ in range(delay))
        self._rpm_queue.append(rpm)
        return self._rpm_queue.popleft()

    # ------------------------------------------------------------------- wind
    def motor_rpm(self, rpm_cmd: np.ndarray) -> np.ndarray:
        """Advance the motor model by one physics step: delay, then first-order lag.

        Before the first command the motors are taken to be spinning at hover RPM.
        """
        rpm_cmd = np.asarray(rpm_cmd, dtype=float)
        d = self.dr_params.motor_delay_phys
        if d > 0:
            if not self._phys_queue:
                self._phys_queue.extend(np.full(4, self.HOVER_RPM) for _ in range(d))
            self._phys_queue.append(rpm_cmd)
            rpm_cmd = self._phys_queue.popleft()
        tau = self.dr_params.motor_tau
        if tau <= 0:
            self._motor_rpm = rpm_cmd
            return rpm_cmd
        if self._motor_rpm is None:
            self._motor_rpm = np.full(4, self.HOVER_RPM)
        alpha = 1.0 - np.exp(-self.PYB_TIMESTEP / tau)
        self._motor_rpm = self._motor_rpm + alpha * (rpm_cmd - self._motor_rpm)
        return self._motor_rpm

    def _physics(self, rpm, nth_drone):
        rpm = self.motor_rpm(rpm)
        eff = self.dr_params.motor_efficiency
        if not np.all(eff == 1.0):
            rpm = rpm * np.sqrt(eff)  # thrust and drag torque scale with rpm^2
        super()._physics(rpm, nth_drone)
        force = self.wind_force_now()
        if not force.any():
            return
        pos, _ = p.getBasePositionAndOrientation(self.DRONE_IDS[nth_drone], physicsClientId=self.CLIENT)
        p.applyExternalForce(
            self.DRONE_IDS[nth_drone],
            -1,
            forceObj=force.tolist(),
            posObj=pos,
            flags=p.WORLD_FRAME,
            physicsClientId=self.CLIENT,
        )

    def wind_force_now(self) -> np.ndarray:
        """Advance the gust process by one physics step; return the total wind force [N]."""
        sigma = self.dr_params.gust_std
        if sigma > 0:
            dt, tau = self.PYB_TIMESTEP, self.randomization.gust_tau
            noise = self._dr_rng.standard_normal(3) * _HORIZONTAL
            self._gust += -self._gust * dt / tau + sigma * np.sqrt(2 * dt / tau) * noise
        return self.dr_params.wind_force + self._gust

    # ------------------------------------------------------------ observation
    def _computeObs(self):
        obs = super()._computeObs()
        if self.dr_params.obs_noise > 0:
            noise = self._dr_rng.standard_normal(12) * OBS_NOISE_STD * self.dr_params.obs_noise
            obs = obs.copy()
            obs[0, :12] += noise.astype(obs.dtype)
        return obs

    # ------------------------------------------------------------- reporting
    def trajectory_extras(self) -> dict:
        """Merged into trajectory metadata by :func:`quadrl.rollout.run_episode`."""
        base: dict[str, Any] = getattr(super(), "trajectory_extras", dict)()
        return {**base, "randomization": self.dr_params.as_dict()}


def randomized(env_cls: type) -> type:
    """Return a subclass of ``env_cls`` (HoverEnv or any subclass) with domain randomisation."""
    if issubclass(env_cls, RandomizationMixin):
        return env_cls
    if not issubclass(env_cls, HoverEnv):
        raise TypeError(f"{env_cls.__name__} is not a HoverEnv subclass")
    return type(f"Randomized{env_cls.__name__}", (RandomizationMixin, env_cls), {})


RandomizedHoverEnv = randomized(HoverEnv)
