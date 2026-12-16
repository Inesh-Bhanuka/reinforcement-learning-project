"""quadrl: reinforcement learning for quadcopter hover, waypoint following and gate racing.

Built on gym-pybullet-drones (PyBullet physics, Crazyflie 2.x) and Stable-Baselines3.

Package overview
----------------
``quadrl.envs``
    Gymnasium environments: :class:`~quadrl.envs.HoverEnv`, :class:`~quadrl.envs.WaypointEnv`,
    the Phase 3 robust variants :class:`~quadrl.envs.RobustHoverEnv` /
    :class:`~quadrl.envs.RobustWaypointEnv` (+/-25% RPM, 48 Hz, error-integral observation)
    and the gate racer :class:`~quadrl.envs.GateRaceEnv`. Also registered with Gymnasium as
    ``quadrl/Hover-v0``, ``quadrl/Waypoint-v0``, ``quadrl/RobustHover-v0``,
    ``quadrl/RobustWaypoint-v0`` and ``quadrl/GateRace-v0``.
``quadrl.randomization``
    Domain randomisation (mass, wind and gusts, motor lag / delay, thrust spread, sensor
    noise) for any of the envs: ``randomized(EnvClass)(randomization=RandomizationConfig(...))``.
``quadrl.baselines``
    Classical controllers: the cascaded PID hover baseline and the PID gate racer.
``quadrl.rollout``
    The controller protocol, :func:`~quadrl.rollout.run_episode`, the trajectory file
    format and tracking metrics.
``quadrl.warmstart``
    Load a policy into a network with a wider observation (hover -> racing).
``quadrl.viz`` / ``quadrl.plotting``
    Helpers for the trajectory visualisers and the shared figure style.

Importing ``quadrl`` itself is cheap (no NumPy / PyBullet); import the submodules you need.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
