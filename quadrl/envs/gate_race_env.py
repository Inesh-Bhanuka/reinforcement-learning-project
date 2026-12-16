"""Phase 2: gate racing on the robust (±25% RPM, 48 Hz) env stack.

A *track* is an ordered list of square gates. Each gate is a dict
``{"pos": [x, y, z], "yaw": rad, "size": m}``: ``size`` is the inner opening
(square), the opening lies in the gate's local y-z plane, and the gate is passed
in the direction of its normal ``n = (cos yaw, sin yaw, 0)``. This is the same
convention as ``quadrl.viz.gate_frame`` and ``viewer/app.js``'s ``makeGate``
(frame bars along local y and z, group rotated by ``yaw`` about world z).

Gate detection is purely geometric (no gate bodies in PyBullet):

* every control step the drone moves from ``p0`` to ``p1``; for each gate the
  signed distances ``d = n . (p - c)`` tell whether the segment crossed the gate
  plane, and where (linear interpolation);
* the crossing point is expressed in the gate frame (lateral ``t = (-sin yaw,
  cos yaw, 0)``, vertical ``z``). If both offsets are within ``size / 2 -
  drone_radius`` the drone flew through the opening;
* a *forward* crossing (``d0 < 0 <= d1``) of the *next* gate through the opening
  counts as a pass. Crossing backwards, crossing a gate that is not next, or
  crossing the next gate's plane outside the frame counts for nothing;
* crossing any gate's plane inside the frame's outer square but outside the
  shrunken opening is a frame hit, which ends the episode as a crash (the frame
  is ``frame_width`` wide, like the drawn bars).

The drone is a point with a radius (``drone_radius``, 6 cm: a CF2X is ~9 cm
motor to motor plus props). This misses grazing a bar *without* crossing the
plane, which a real frame would catch; with 4 cm bars it is a small gap.

Laps: the track is flown ``laps`` times; ``gates_total = laps * len(track)``.
Lap ``k`` ends when its last gate is passed; ``lap_times[k]`` is the time since
the end of the previous lap (lap 1 includes the take-off from the start pad).
The episode ends on finish (terminated, ``info["finished"]``), crash (floor,
flip > 60 deg, frame hit, leaving the 2 m x 2 m x 2.5 m arena), or the time limit
(truncated).

Reward (per control step; the parent HoverEnv reward is *not* used)
--------------------------------------------------------------------
::

    r = progress_coef * (d_prev - d_now)          # d = distance to the next gate's centre
      + gate_bonus      on each gate pass         # once per gate per lap: not farmable
      - time_cost                                 # every step
      - spin_coef * ||omega||                     # body-rate sanity
      - tilt_coef * max(0, tilt - tilt_free)      # only beyond 35 deg
      - (crash_penalty + time_cost * steps_left)  # on a crash
      + SmoothnessMixin terms (action rate / jerk / spin), RACE_SMOOTH weights

* Every per-step term is <= 0 apart from progress, and progress telescopes: its
  sum over a gate is (distance at the previous pass - distance at this pass),
  independent of the path. So the return of a finished run is a constant minus
  ``time_cost * steps`` minus penalties: *finishing faster is strictly better*.
* A crash pays the time cost of every step left until the time limit, so
  crashing early can never beat flying on (the waypoint lesson: the episode must
  not get cheaper by ending it).
* Gate bonuses are paid only for the next gate, and the next index moves on
  after a pass, so going back and forth through a gate pays nothing extra.
* The precision bonus of SMOOTH_PRESET is switched off (it would pay for
  loitering at a gate centre); the extra tilt term too (racing needs tilt; the
  tilt sanity term above takes over).

Observation
-----------
``(1, 116)``: the hover policy's 111 entries with the *next gate centre* as the
target (``[p - c_next (3), rpy, vel, omega, action buffer 24 x 4, error integral
3]``) followed by 5 racing entries: ``cos yaw_next, sin yaw_next`` (the direction
to fly through the next gate) and ``c_after_next - p`` (the gate after next, so
the policy can plan the exit line). ``quadrl.warmstart.expand_policy_obs`` loads a
111-input policy into this shape with zero weights on the new columns, so it
starts out flying exactly like the hover policy.

Error integral: reset to zero at every gate (``integral_keep_on_target_change=0``,
the RobustWaypointEnv default). Between gates the clipped error is mostly the
approach itself, not a disturbance, so carrying it across gates would only
carry a bias in the direction of the previous leg.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gymnasium import spaces
from numpy.typing import ArrayLike

from quadrl.envs.hover_env import HoverEnv
from quadrl.envs.robust_env import (
    ROBUST_ACTION_SCALE,
    ROBUST_CTRL_FREQ,
    SMOOTH_PRESET,
    ErrorIntegralMixin,
    SmoothnessMixin,
)

#: Smoothness shaping for racing: SMOOTH_PRESET's action-rate, jerk and spin terms, without the precision
#: bonus (farmable at a gate centre) and without the extra tilt term (racing needs tilt).
RACE_SMOOTH = replace(SMOOTH_PRESET, tilt=0.0, precision=0.0)

GATE_SIZE = 0.6  # m, inner opening


def _ring(n: int, radius_x: float, radius_y: float, heights, phase: float = 0.0) -> list[dict]:
    """Gates on an ellipse, flown counter-clockwise, normal along the tangent."""
    gates = []
    for k in range(n):
        th = phase + 2 * np.pi * k / n
        pos = [radius_x * np.cos(th), radius_y * np.sin(th), heights[k % len(heights)]]
        tangent = np.array([-radius_x * np.sin(th), radius_y * np.cos(th)])
        gates.append(
            {"pos": [float(v) for v in pos], "yaw": float(np.arctan2(tangent[1], tangent[0])), "size": GATE_SIZE}
        )
    return gates


def _figure8(radius: float = 0.8, heights=(1.0, 1.25, 1.0, 0.75, 1.0, 1.25)) -> list[dict]:
    """Figure eight of two circles of ``radius`` touching at the origin, 3 gates per lobe.

    The right lobe (centre (+r, 0)) is flown counter-clockwise and the left lobe (centre (-r, 0))
    clockwise, so the path goes through the origin heading -y both times. Gates sit at the bottom,
    outer end and top of each lobe, with the normal along the direction of flight.
    """
    gates = []
    # right lobe, CCW: bottom, right end, top (angle phi from the centre, heading phi + 90 deg)
    for k, phi in enumerate((-np.pi / 2, 0.0, np.pi / 2)):
        pos = [radius + radius * np.cos(phi), radius * np.sin(phi), heights[k]]
        gates.append({"pos": [float(v) for v in pos], "yaw": float(phi + np.pi / 2), "size": GATE_SIZE})
    # left lobe, CW: bottom, left end, top (heading phi - 90 deg)
    for k, phi in enumerate((-np.pi / 2, np.pi, np.pi / 2)):
        pos = [-radius + radius * np.cos(phi), radius * np.sin(phi), heights[3 + k]]
        gates.append(
            {
                "pos": [float(v) for v in pos],
                "yaw": float(np.arctan2(np.sin(phi - np.pi / 2), np.cos(phi - np.pi / 2))),
                "size": GATE_SIZE,
            }
        )
    return gates


#: Named tracks, sized for a ~3 x 3 m arena at 0.6-1.4 m height.
TRACKS: dict[str, list[dict]] = {
    "circle": _ring(6, 1.2, 1.2, heights=(1.0, 1.2, 1.0, 0.8), phase=-np.pi / 2),
    "figure8": _figure8(),
}


def gate_normal(yaw: float) -> np.ndarray:
    """Unit normal of a gate with heading ``yaw``: the direction it is passed in."""
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def gate_crossing(
    p0: ArrayLike, p1: ArrayLike, gate: dict, drone_radius: float = 0.0, frame_width: float = 0.04
) -> tuple[str | None, int]:
    """Classify the segment ``p0 -> p1`` against one gate.

    Returns ``(kind, direction)``: ``kind`` is ``None`` (plane not crossed, or crossed
    outside the frame), ``"pass"`` (through the opening, shrunk by ``drone_radius``) or
    ``"hit"`` (through the frame); ``direction`` is +1 forward (along the normal), -1
    backward, 0 if not crossed.
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    c, n = np.asarray(gate["pos"], float), gate_normal(gate["yaw"])
    d0, d1 = float(n @ (p0 - c)), float(n @ (p1 - c))
    if d0 < 0 <= d1:
        direction = 1
    elif d1 < 0 <= d0:
        direction = -1
    else:
        return None, 0
    x = p0 + (p1 - p0) * (d0 / (d0 - d1))
    tvec = np.array([-np.sin(gate["yaw"]), np.cos(gate["yaw"]), 0.0])
    lat, vert = abs(float(tvec @ (x - c))), abs(float(x[2] - c[2]))
    half = gate["size"] / 2
    if lat <= half - drone_radius and vert <= half - drone_radius:
        return "pass", direction
    if lat <= half + frame_width + drone_radius and vert <= half + frame_width + drone_radius:
        return "hit", direction
    return None, direction


class GateRaceBase(HoverEnv):
    """Gate racing task on top of HoverEnv (see the module docstring). Use :class:`GateRaceEnv`."""

    def __init__(
        self,
        track: str | Sequence[str] | Sequence[dict] = "circle",
        laps: int = 2,
        gate_jitter_pos: float = 0.0,
        gate_jitter_yaw: float = 0.0,
        gate_size: float | None = None,
        start_jitter: float = 0.1,
        drone_radius: float = 0.06,
        frame_width: float = 0.04,
        progress_coef: float = 10.0,
        gate_bonus: float = 5.0,
        time_cost: float = 0.05,
        crash_penalty: float = 10.0,
        spin_coef: float = 0.01,
        tilt_coef: float = 1.0,
        tilt_free_deg: float = 35.0,
        episode_len_sec: float = 25.0,
        ctrl_freq: int = 30,
        pyb_freq: int = 240,
        gui: bool = False,
        record: bool = False,
        drone_model: DroneModel = DroneModel.CF2X,
        physics: Physics = Physics.PYB,
        action_scale: float = 0.05,
    ):
        self.TRACK_NAMES = [track] if isinstance(track, str) else None
        if isinstance(track, (list, tuple)) and track and isinstance(track[0], str):
            self.TRACK_NAMES = list(track)  # sample one of these named tracks per episode
        self._custom_track = None if self.TRACK_NAMES else [dict(g) for g in track]  # type: ignore[arg-type]
        for name in self.TRACK_NAMES or []:
            if name not in TRACKS:
                raise ValueError(f"unknown track {name!r}; known: {sorted(TRACKS)}")
        self.LAPS = int(laps)
        self.GATE_JITTER_POS = float(gate_jitter_pos)
        self.GATE_JITTER_YAW = float(gate_jitter_yaw)
        self.GATE_SIZE = gate_size
        self.START_JITTER = float(start_jitter)
        self.DRONE_RADIUS = float(drone_radius)
        self.FRAME_WIDTH = float(frame_width)
        self.PROGRESS_COEF = float(progress_coef)
        self.GATE_BONUS = float(gate_bonus)
        self.TIME_COST = float(time_cost)
        self.CRASH_PENALTY = float(crash_penalty)
        self.SPIN_COEF = float(spin_coef)
        self.TILT_COEF = float(tilt_coef)
        self.TILT_FREE = np.deg2rad(tilt_free_deg)
        self._track_rng = np.random.default_rng()
        self.track_name = (self.TRACK_NAMES or ["custom"])[0]
        self.gates = self._make_gates(self._track_rng, jitter=False)
        self._reset_race_state()
        super().__init__(
            target_pos=self.gates[0]["pos"],
            start_box=((0, 0), (0, 0), (0, 0)),
            episode_len_sec=episode_len_sec,
            ctrl_freq=ctrl_freq,
            pyb_freq=pyb_freq,
            gui=gui,
            record=record,
            drone_model=drone_model,
            physics=physics,
            action_scale=action_scale,
        )
        self.MAX_STEPS = int(self.EPISODE_LEN_SEC * self.CTRL_FREQ)

    # ------------------------------------------------------------------ track
    def set_track_params(
        self, gate_jitter_pos: float | None = None, gate_jitter_yaw: float | None = None, time_cost: float | None = None
    ) -> None:
        """Change jitter / time cost (takes effect at the next reset or step); used for curricula."""
        if gate_jitter_pos is not None:
            self.GATE_JITTER_POS = float(gate_jitter_pos)
        if gate_jitter_yaw is not None:
            self.GATE_JITTER_YAW = float(gate_jitter_yaw)
        if time_cost is not None:
            self.TIME_COST = float(time_cost)

    def _make_gates(self, rng: np.random.Generator, jitter: bool = True) -> list[dict]:
        if self.TRACK_NAMES:
            self.track_name = (
                self.TRACK_NAMES[int(rng.integers(len(self.TRACK_NAMES)))]
                if len(self.TRACK_NAMES) > 1
                else self.TRACK_NAMES[0]
            )
            base = TRACKS[self.track_name]
        else:
            assert self._custom_track is not None
            base = self._custom_track
        gates = []
        for g in base:
            pos = np.asarray(g["pos"], float).copy()
            yaw = float(g["yaw"])
            if jitter and self.GATE_JITTER_POS > 0:
                pos += rng.uniform(-1, 1, 3) * self.GATE_JITTER_POS * np.array([1.0, 1.0, 0.5])
            if jitter and self.GATE_JITTER_YAW > 0:
                yaw += float(rng.uniform(-1, 1)) * self.GATE_JITTER_YAW
            size = float(self.GATE_SIZE if self.GATE_SIZE is not None else g.get("size", GATE_SIZE))
            gates.append({"pos": [float(v) for v in pos], "yaw": float(yaw), "size": size})
        return gates

    def _start_pos(self, rng: np.random.Generator) -> np.ndarray:
        """Start pad 0.8 m before the first gate, on the floor (take-off is part of lap 1)."""
        g = self.gates[0]
        p = np.asarray(g["pos"], float) - 0.8 * gate_normal(g["yaw"])
        p[:2] += rng.uniform(-1, 1, 2) * self.START_JITTER
        p[2] = 0.05 + rng.uniform(0, 1) * self.START_JITTER
        return p.reshape(1, 3)

    def _reset_race_state(self) -> None:
        self.gate_idx = 0  # index into the flattened lap sequence
        self.gates_passed = 0
        self.lap_times: list[float] = []
        self._lap_start_t = 0.0
        self.finished = False
        self.frame_hit = False
        self._ctrl_steps = 0
        self._prev_pos: np.ndarray | None = None
        self._prev_dist: float | None = None
        self._step_progress = 0.0
        self._step_bonus = 0.0
        self._pending_update = False

    @property
    def gates_total(self) -> int:
        return self.LAPS * len(self.gates)

    def gate(self, k: int) -> dict:
        """k-th gate of the flattened lap sequence (clamped to the last one)."""
        k = min(k, self.gates_total - 1)
        return self.gates[k % len(self.gates)]

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._start_rng = np.random.default_rng(seed)
            self._track_rng = np.random.default_rng((seed, 0x6A7E))
        self.gates = self._make_gates(self._track_rng)
        self._reset_race_state()
        self.INIT_XYZS = self._start_pos(self._start_rng)
        self.TARGET_POS = np.asarray(self.gates[0]["pos"], float).copy()
        self._prev_pos = self.INIT_XYZS[0].copy()
        self._prev_dist = float(np.linalg.norm(self.TARGET_POS - self._prev_pos))
        return BaseRLAviary.reset(self, seed=seed, options=options)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._pending_update = True
        return super().step(action)

    def _update_race(self) -> None:
        """Gate events of the last control step (runs once per step, first thing in _computeObs)."""
        pos = self._getDroneStateVector(0)[0:3].copy()
        self._ctrl_steps += 1
        self._step_bonus = 0.0
        dist = float(np.linalg.norm(self.TARGET_POS - pos))
        assert self._prev_dist is not None and self._prev_pos is not None, "call reset() before step()"
        self._step_progress = self._prev_dist - dist
        if not self.finished:
            nxt = self.gate_idx % len(self.gates)
            for k, g in enumerate(self.gates):
                kind, direction = gate_crossing(self._prev_pos, pos, g, self.DRONE_RADIUS, self.FRAME_WIDTH)
                if kind == "hit":
                    self.frame_hit = True
                elif kind == "pass" and direction > 0 and k == nxt:
                    self.gate_idx += 1
                    self.gates_passed += 1
                    self._step_bonus += self.GATE_BONUS
                    if self.gate_idx % len(self.gates) == 0:
                        t = self._ctrl_steps / self.CTRL_FREQ
                        self.lap_times.append(t - self._lap_start_t)
                        self._lap_start_t = t
                    if self.gate_idx >= self.gates_total:
                        self.finished = True
                    break
        self.TARGET_POS = np.asarray(self.gate(self.gate_idx)["pos"], float).copy()
        self._prev_dist = float(np.linalg.norm(self.TARGET_POS - pos))
        self._prev_pos = pos

    # ------------------------------------------------------------- gym hooks
    def _computeObs(self):
        if self._pending_update:
            self._pending_update = False
            self._update_race()
        return super()._computeObs()

    def _crashed(self, s) -> bool:
        return bool(super()._crashed(s) or self.frame_hit)

    def _computeReward(self) -> float:
        s = self._getDroneStateVector(0)
        rpy, ang_vel = s[7:10], s[13:16]
        tilt = float(np.arccos(np.clip(np.cos(rpy[0]) * np.cos(rpy[1]), -1, 1)))
        r = self.PROGRESS_COEF * self._step_progress + self._step_bonus - self.TIME_COST
        r -= self.SPIN_COEF * float(np.linalg.norm(ang_vel))
        r -= self.TILT_COEF * max(0.0, tilt - self.TILT_FREE)
        if self._crashed(s):
            r -= self.CRASH_PENALTY + self.TIME_COST * max(0, self.MAX_STEPS - self._ctrl_steps)
        return float(r)

    def _computeTerminated(self) -> bool:
        return bool(self.finished or self._crashed(self._getDroneStateVector(0)))

    def _computeTruncated(self) -> bool:
        return self._ctrl_steps >= self.MAX_STEPS

    def _computeInfo(self) -> dict:
        s = self._getDroneStateVector(0)
        return {
            "dist_to_target": float(np.linalg.norm(self.TARGET_POS - s[0:3])),
            "gate_idx": int(self.gate_idx),
            "gates_passed": int(self.gates_passed),
            "gates_total": int(self.gates_total),
            "laps_done": len(self.lap_times),
            "lap_times": list(self.lap_times),
            "finished": bool(self.finished),
            "frame_hit": bool(self.frame_hit),
            "crashed": bool(self._crashed(s)),
            "is_success": bool(self.finished),
        }

    def trajectory_extras(self) -> dict:
        return {
            "gates": [dict(g) for g in self.gates],
            "track": self.track_name,
            "laps": self.LAPS,
            "lap_times": [float(t) for t in self.lap_times],
            "gates_passed": int(self.gates_passed),
            "gates_total": int(self.gates_total),
            "finished": bool(self.finished),
            "frame_hit": bool(self.frame_hit),
        }


class GateRaceEnv(SmoothnessMixin, ErrorIntegralMixin, GateRaceBase):
    """Gate racing with the robust stack: ±25% RPM, 48 Hz, error integral, racing obs extras (1, 116)."""

    N_RACE_OBS = 5

    def __init__(
        self,
        *args,
        action_scale: float = ROBUST_ACTION_SCALE,
        ctrl_freq: int = ROBUST_CTRL_FREQ,
        smooth_weights=RACE_SMOOTH,
        race_obs: bool = True,
        **kwargs,
    ):
        self.RACE_OBS = bool(race_obs)
        super().__init__(*args, action_scale=action_scale, ctrl_freq=ctrl_freq, smooth_weights=smooth_weights, **kwargs)

    def _observationSpace(self):
        space = super()._observationSpace()
        if not self.RACE_OBS:
            return space
        n = self.N_RACE_OBS
        low = np.hstack([space.low, np.full((1, n), -np.inf, dtype=np.float32)])
        high = np.hstack([space.high, np.full((1, n), np.inf, dtype=np.float32)])
        return spaces.Box(low=low, high=high, dtype=np.float32)

    def race_features(self) -> np.ndarray:
        pos = self._getDroneStateVector(0)[0:3]
        yaw = self.gate(self.gate_idx)["yaw"]
        after = np.asarray(self.gate(self.gate_idx + 1)["pos"], float) - pos
        return np.array([np.cos(yaw), np.sin(yaw), *after], dtype=np.float32)

    def _computeObs(self):
        obs = super()._computeObs()
        if not self.RACE_OBS:
            return obs
        return np.hstack([obs, self.race_features().reshape(1, -1)]).astype(np.float32)
