"""Waypoint following built on :class:`HoverEnv`.

Each episode samples a short course of ``num_waypoints`` points inside a safe box.
The *active* waypoint is written to ``self.TARGET_POS``, so the observation is
exactly HoverEnv's (position relative to the current target, attitude, velocities,
0.5 s action buffer; shape (1, 72)). That is what lets a hover policy be fine-tuned
here, or even fly the course zero-shot.

Two ways to advance the active waypoint:

* ``mode="reach"`` (default): advance once the drone has stayed within
  ``reach_radius`` of the waypoint for ``dwell_sec``. The episode ends successfully
  (``truncated=True``, ``info["course_complete"]=True``) after the last waypoint has
  been held for ``final_hold_sec``.
* ``mode="timed"``: the target moves to the next waypoint every ``timed_period_sec``
  regardless of where the drone is; the course is complete after the last period.

Completing the course *terminates* the episode (``info["course_complete"]`` and
``info["crashed"]`` tell the two terminal cases apart).

Reward = HoverEnv's shaped reward (distance, tilt, spin, smoothness, crash)
       + ``progress_coef`` * (decrease in distance to the active waypoint)
       + ``reach_bonus`` each time a waypoint is reached
       + on completion (reach mode), ``finish_bonus_per_step`` for every control
         step left before the time limit.

The finish bonus pays out the per-step reward the drone would have earned by
hovering perfectly for the rest of the episode. Without it, a dense positive
per-step reward makes *slow* flights score higher (an early finish just ends the
income), and a first training run duly learned to dawdle.
"""

from __future__ import annotations

import numpy as np
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from quadrl.envs.hover_env import HoverEnv


class WaypointEnv(HoverEnv):
    """Single drone flying through a random sequence of waypoints."""

    def __init__(
        self,
        num_waypoints: int | tuple[int, int] = (4, 5),
        waypoint_box=((-1.0, 1.0), (-1.0, 1.0), (0.5, 1.5)),
        min_spacing: float = 0.5,
        max_spacing: float = 1.5,
        mode: str = "reach",
        reach_radius: float = 0.15,
        dwell_sec: float = 0.1,
        final_hold_sec: float = 1.0,
        timed_period_sec: float = 4.0,
        reach_bonus: float = 10.0,
        finish_bonus_per_step: float = 1.0,
        progress_coef: float = 5.0,
        episode_len_sec: float = 20.0,
        start_box=((-0.5, 0.5), (-0.5, 0.5), (0.05, 0.5)),
        ctrl_freq: int = 30,
        pyb_freq: int = 240,
        gui: bool = False,
        record: bool = False,
        drone_model: DroneModel = DroneModel.CF2X,
        physics: Physics = Physics.PYB,
        action_scale: float = 0.05,
    ):
        if mode not in ("reach", "timed"):
            raise ValueError(f"mode must be 'reach' or 'timed', got {mode!r}")
        if isinstance(num_waypoints, int):
            num_waypoints = (num_waypoints, num_waypoints)
        self.NUM_WAYPOINTS = (int(num_waypoints[0]), int(num_waypoints[1]))
        self.WAYPOINT_BOX = np.asarray(waypoint_box, dtype=float)
        self.MIN_SPACING = float(min_spacing)
        self.MAX_SPACING = float(max_spacing)
        self.MODE = mode
        self.REACH_RADIUS = float(reach_radius)
        self.DWELL_SEC = float(dwell_sec)
        self.FINAL_HOLD_SEC = float(final_hold_sec)
        self.TIMED_PERIOD_SEC = float(timed_period_sec)
        self.REACH_BONUS = float(reach_bonus)
        self.FINISH_BONUS_PER_STEP = float(finish_bonus_per_step)
        self.PROGRESS_COEF = float(progress_coef)
        # Placeholder course so the parent constructor (which computes nothing
        # target-dependent beyond TARGET_POS) has something to point at.
        self.waypoints = np.array([[0.0, 0.0, 1.0]])
        self._reset_course_state()
        super().__init__(
            target_pos=self.waypoints[0],
            start_box=start_box,
            episode_len_sec=episode_len_sec,
            ctrl_freq=ctrl_freq,
            pyb_freq=pyb_freq,
            gui=gui,
            record=record,
            drone_model=drone_model,
            physics=physics,
            action_scale=action_scale,
        )
        self._dwell_steps = max(1, int(round(self.DWELL_SEC * self.CTRL_FREQ)))
        self._hold_steps = max(1, int(round(self.FINAL_HOLD_SEC * self.CTRL_FREQ)))

    # ------------------------------------------------------------------ course
    def _sample_waypoints(self, rng: np.random.Generator, start: np.ndarray) -> np.ndarray:
        """Rejection-sample a course; each point is MIN..MAX_SPACING from the previous one."""
        k = int(rng.integers(self.NUM_WAYPOINTS[0], self.NUM_WAYPOINTS[1] + 1))
        lo, hi = self.WAYPOINT_BOX[:, 0], self.WAYPOINT_BOX[:, 1]
        pts, prev = [], np.asarray(start, dtype=float)
        for _ in range(k):
            for _attempt in range(1000):
                p = rng.uniform(lo, hi)
                d = np.linalg.norm(p - prev)
                if self.MIN_SPACING <= d <= self.MAX_SPACING:
                    break
            pts.append(p)
            prev = p
        return np.asarray(pts)

    def _reset_course_state(self) -> None:
        self.wp_idx = 0
        self.waypoints_reached = 0
        self.course_complete = False
        self._final_reached = False
        self._dwell = 0
        self._ctrl_steps = 0
        self._prev_dist: float | None = None
        self._step_progress = 0.0
        self._step_bonus = 0.0
        self._pending_update = False

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._start_rng = np.random.default_rng(seed)
        self.INIT_XYZS = self._sample_start(self._start_rng)
        self.waypoints = self._sample_waypoints(self._start_rng, self.INIT_XYZS[0])
        self._reset_course_state()
        self.TARGET_POS = self.waypoints[0].copy()
        self._prev_dist = float(np.linalg.norm(self.TARGET_POS - self.INIT_XYZS[0]))
        # Skip HoverEnv.reset (it would resample the start); go straight to the base class.
        return BaseRLAviary.reset(self, seed=seed, options=options)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        # The base step computes obs -> reward -> terminated -> truncated -> info.
        # Updating the course at the start of _computeObs means the observation
        # already points at the new waypoint and the reward sees this step's events.
        self._pending_update = True
        return super().step(action)

    def _update_waypoint(self) -> None:
        """Advance the active waypoint from the drone's current state (one control step)."""
        pos = self._getDroneStateVector(0)[0:3]
        dist = float(np.linalg.norm(self.TARGET_POS - pos))
        self._step_progress = 0.0 if self._prev_dist is None else self._prev_dist - dist
        self._step_bonus = 0.0
        self._ctrl_steps += 1
        last = len(self.waypoints) - 1

        if self.MODE == "reach":
            self._dwell = self._dwell + 1 if dist < self.REACH_RADIUS else 0
            if self.wp_idx < last and self._dwell >= self._dwell_steps:
                self.wp_idx += 1
                self.waypoints_reached += 1
                self._step_bonus = self.REACH_BONUS
                self._dwell = 0
            elif self.wp_idx == last and not self.course_complete:
                # Bonus once: re-entering the radius must not pay again (the policy
                # would learn to bounce in and out of the last waypoint to farm it).
                if self._dwell >= self._dwell_steps and not self._final_reached:
                    self._final_reached = True
                    self.waypoints_reached += 1
                    self._step_bonus = self.REACH_BONUS
                if self._dwell >= self._hold_steps:
                    self.course_complete = True
                    remaining = max(0, int(self.EPISODE_LEN_SEC * self.CTRL_FREQ) - self._ctrl_steps)
                    self._step_bonus += self.FINISH_BONUS_PER_STEP * remaining
        else:  # timed
            t = self._ctrl_steps / self.CTRL_FREQ
            idx = min(int(t // self.TIMED_PERIOD_SEC), last)
            if idx != self.wp_idx:
                self.wp_idx = idx
            if dist < self.REACH_RADIUS:
                self.waypoints_reached = max(self.waypoints_reached, self.wp_idx + 1)
            self.course_complete = t >= self.TIMED_PERIOD_SEC * len(self.waypoints)

        self.TARGET_POS = self.waypoints[self.wp_idx].copy()
        self._prev_dist = float(np.linalg.norm(self.TARGET_POS - pos))

    # ------------------------------------------------------------- gym hooks
    def _computeObs(self):
        if self._pending_update:
            self._pending_update = False
            self._update_waypoint()
        return super()._computeObs()

    def _computeReward(self) -> float:
        r = super()._computeReward()
        return float(r + self.PROGRESS_COEF * self._step_progress + self._step_bonus)

    def _computeTerminated(self) -> bool:
        return bool(super()._computeTerminated() or self.course_complete)

    def _computeInfo(self) -> dict:
        info = super()._computeInfo()
        info.update(
            waypoint_idx=int(self.wp_idx),
            waypoints_reached=int(self.waypoints_reached),
            num_waypoints=int(len(self.waypoints)),
            course_complete=bool(self.course_complete),
            crashed=bool(self._crashed(self._getDroneStateVector(0))),
            is_success=bool(self.course_complete),  # picked up by SB3's EvalCallback
        )
        return info

    def trajectory_extras(self) -> dict:
        return {
            "waypoints": self.waypoints.tolist(),
            "mode": self.MODE,
            "reach_radius": self.REACH_RADIUS,
            "waypoints_reached": int(self.waypoints_reached),
            "course_complete": bool(self.course_complete),
        }
