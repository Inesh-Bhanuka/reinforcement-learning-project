"""Minimal hover task built on gym-pybullet-drones.

The agent controls the four motor RPMs of a Crazyflie 2.x (as offsets of
+/-``action_scale`` around hover RPM, default 5%) and must fly from a random
start position to a target point and hold it there.

Compared with the library's own HoverAviary this environment:
  * observes position *relative to the target*, so the same policy shape
    carries over to waypoint following and gate racing later;
  * randomises the start position every episode;
  * uses a dense, shaped reward (distance, attitude, spin rate, smoothness);
  * terminates on crashes and flips instead of silently truncating.
"""

from __future__ import annotations

import numpy as np
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics
from gymnasium import spaces


class HoverEnv(BaseRLAviary):
    """Single-drone hover: reach and hold ``target_pos``."""

    def __init__(
        self,
        target_pos=(0.0, 0.0, 1.0),
        start_box=((-0.5, 0.5), (-0.5, 0.5), (0.05, 0.5)),
        episode_len_sec: float = 8.0,
        ctrl_freq: int = 30,
        pyb_freq: int = 240,
        gui: bool = False,
        record: bool = False,
        drone_model: DroneModel = DroneModel.CF2X,
        physics: Physics = Physics.PYB,
        action_scale: float = 0.05,
    ):
        # rpm = HOVER_RPM * (1 + action_scale * a), a in [-1, 1]. The default 0.05 is the
        # library's own RPM mapping (0.90-1.10x hover thrust); see RobustHoverEnv for wider.
        self.ACTION_SCALE = float(action_scale)
        self.TARGET_POS = np.asarray(target_pos, dtype=float)
        self.START_BOX = np.asarray(start_box, dtype=float)
        self.EPISODE_LEN_SEC = episode_len_sec
        # Bounds of the flight arena; leaving them ends the episode.
        self.ARENA_XY = 2.0
        self.ARENA_Z = 2.5
        self.MAX_TILT = np.deg2rad(60)
        self._start_rng = np.random.default_rng()
        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=self._sample_start(self._start_rng),
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=ObservationType.KIN,
            act=ActionType.RPM,
        )

    # ------------------------------------------------------------------ reset
    def _sample_start(self, rng: np.random.Generator) -> np.ndarray:
        lo, hi = self.START_BOX[:, 0], self.START_BOX[:, 1]
        return rng.uniform(lo, hi).reshape(1, 3)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._start_rng = np.random.default_rng(seed)
        self.INIT_XYZS = self._sample_start(self._start_rng)
        return super().reset(seed=seed, options=options)

    # ----------------------------------------------------------------- action
    def _preprocessAction(self, action):
        """Normalised action -> RPM: ``HOVER_RPM * (1 + ACTION_SCALE * a)``, clipped to the motors' range."""
        self.action_buffer.append(action)
        # Same expression (and float32 rounding of the bracket) as the library's ActionType.RPM
        # mapping, so ACTION_SCALE = 0.05 reproduces Phase 1 results bit for bit.
        rpm = self.HOVER_RPM * (1 + self.ACTION_SCALE * np.asarray(action))
        return np.clip(rpm, 0.0, self.MAX_RPM).reshape(self.NUM_DRONES, 4)

    # ------------------------------------------------------------ observation
    def _observationSpace(self):
        space = super()._observationSpace()
        # The library bounds world z at >= 0; target-relative position can be negative.
        low, high = space.low.copy(), space.high.copy()
        low[:, 0:3], high[:, 0:3] = -np.inf, np.inf
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def _computeObs(self):
        obs = super()._computeObs()
        # First three entries are world position; make them target-relative.
        obs[0, 0:3] = obs[0, 0:3] - self.TARGET_POS
        return obs

    # ----------------------------------------------------------------- reward
    def _computeReward(self) -> float:
        s = self._getDroneStateVector(0)
        pos, rpy, ang_vel = s[0:3], s[7:10], s[13:16]
        dist = np.linalg.norm(self.TARGET_POS - pos)

        r_dist = np.exp(-2.0 * dist)  # 1 at target, decays smoothly
        r_tilt = -0.1 * (abs(rpy[0]) + abs(rpy[1]))  # stay level
        r_spin = -0.01 * np.linalg.norm(ang_vel)  # no wild rotations
        r_smooth = 0.0
        if len(self.action_buffer) >= 2:
            r_smooth = -0.02 * float(np.linalg.norm(self.action_buffer[-1] - self.action_buffer[-2]))
        r_crash = -10.0 if self._crashed(s) else 0.0
        return float(r_dist + r_tilt + r_spin + r_smooth + r_crash)

    # ------------------------------------------------------------ termination
    def _crashed(self, s) -> bool:
        pos, rpy = s[0:3], s[7:10]
        out_of_arena = abs(pos[0]) > self.ARENA_XY or abs(pos[1]) > self.ARENA_XY or pos[2] > self.ARENA_Z
        flipped = abs(rpy[0]) > self.MAX_TILT or abs(rpy[1]) > self.MAX_TILT
        hit_ground = pos[2] < 0.03 and self.step_counter > self.PYB_FREQ  # allow 1 s to take off
        return bool(out_of_arena or flipped or hit_ground)

    def _computeTerminated(self) -> bool:
        return self._crashed(self._getDroneStateVector(0))

    def _computeTruncated(self) -> bool:
        return self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC

    def _computeInfo(self) -> dict:
        s = self._getDroneStateVector(0)
        return {"dist_to_target": float(np.linalg.norm(self.TARGET_POS - s[0:3]))}
