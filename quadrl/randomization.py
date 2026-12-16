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
* **motor delay**: the motors execute the RPM command from ``N`` control steps
  ago (actuator / communication latency, needed for the Phase 3 / HIL work).
  The observation's action history still shows what was *commanded*.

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
after it reloads the drone URDF; motor delay wraps ``_preprocessAction``.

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
from dataclasses import asdict, dataclass, field

import numpy as np
import pybullet as p

from gym_pybullet_drones.utils.enums import Physics

from quadrl.envs import HoverEnv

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
    motor_delay_steps: tuple[int, int] = (0, 0)  # inclusive range, in control steps


@dataclass
class EpisodeParams:
    """The perturbation drawn for one episode."""

    mass_scale: float = 1.0
    wind_force: np.ndarray = field(default_factory=lambda: np.zeros(3))  # N, world frame
    gust_std: float = 0.0  # N
    motor_delay_steps: int = 0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["wind_force"] = [float(x) for x in self.wind_force]
        return d


def sample_params(cfg: RandomizationConfig, rng: np.random.Generator, nominal_mass: float) -> EpisodeParams:
    """Draw one episode's perturbation from ``cfg``."""
    mass_scale = float(rng.uniform(*cfg.mass_scale))
    wind_mag = float(rng.uniform(*cfg.wind_accel)) * nominal_mass
    heading = float(rng.uniform(*cfg.wind_heading))
    wind = np.array([np.cos(heading), np.sin(heading), 0.0]) * wind_mag
    delay = int(rng.integers(cfg.motor_delay_steps[0], cfg.motor_delay_steps[1] + 1))
    return EpisodeParams(mass_scale, wind, cfg.gust_std_accel * nominal_mass, delay)


class RandomizationMixin:
    """Adds mass, wind/gust and motor-delay perturbations to a HoverEnv (sub)class.

    Put it *before* the env class in the bases (``randomized()`` does this). Extra
    constructor argument: ``randomization: RandomizationConfig``.
    """

    def __init__(self, *args, randomization: RandomizationConfig | None = None, **kwargs):
        self.randomization = randomization or RandomizationConfig()
        self._dr_rng = np.random.default_rng()
        self.dr_params = EpisodeParams()
        self._gust = np.zeros(3)
        self._rpm_queue: deque = deque()
        super().__init__(*args, **kwargs)  # calls _housekeeping() with nominal params

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._dr_rng = np.random.default_rng((seed, _SEED_SALT))
        self.dr_params = sample_params(self.randomization, self._dr_rng, self.M)
        if self.PHYSICS == Physics.DYN and (self.dr_params.wind_force.any() or self.dr_params.gust_std > 0):
            raise NotImplementedError("wind is applied in _physics(), which Physics.DYN does not call")
        self._gust = np.zeros(3)
        self._rpm_queue = deque()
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
    def _physics(self, rpm, nth_drone):
        super()._physics(rpm, nth_drone)
        force = self.wind_force_now()
        if not force.any():
            return
        pos, _ = p.getBasePositionAndOrientation(self.DRONE_IDS[nth_drone], physicsClientId=self.CLIENT)
        p.applyExternalForce(
            self.DRONE_IDS[nth_drone], -1, forceObj=force.tolist(), posObj=pos,
            flags=p.WORLD_FRAME, physicsClientId=self.CLIENT,
        )

    def wind_force_now(self) -> np.ndarray:
        """Advance the gust process by one physics step; return the total wind force [N]."""
        sigma = self.dr_params.gust_std
        if sigma > 0:
            dt, tau = self.PYB_TIMESTEP, self.randomization.gust_tau
            noise = self._dr_rng.standard_normal(3) * np.array([1.0, 1.0, 0.0])
            self._gust += -self._gust * dt / tau + sigma * np.sqrt(2 * dt / tau) * noise
        return self.dr_params.wind_force + self._gust

    # ------------------------------------------------------------- reporting
    def trajectory_extras(self) -> dict:
        """Merged into trajectory metadata by :func:`quadrl.rollout.run_episode`."""
        base = getattr(super(), "trajectory_extras", lambda: {})()
        return {**base, "randomization": self.dr_params.as_dict()}


def randomized(env_cls: type) -> type:
    """Return a subclass of ``env_cls`` (HoverEnv or any subclass) with domain randomisation."""
    if issubclass(env_cls, RandomizationMixin):
        return env_cls
    if not issubclass(env_cls, HoverEnv):
        raise TypeError(f"{env_cls.__name__} is not a HoverEnv subclass")
    return type(f"Randomized{env_cls.__name__}", (RandomizationMixin, env_cls), {})


RandomizedHoverEnv = randomized(HoverEnv)
