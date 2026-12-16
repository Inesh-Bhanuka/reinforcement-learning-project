"""PID gate racer: DSLPIDControl following a path through the gate centres.

The path is a polyline: start position, a point straight above it at the first
gate's height (vertical take-off), then for every gate of every lap an
approach point ``c - approach * n``, the centre ``c`` and an exit point
``c + approach * n`` (``n`` = gate normal), so the drone crosses each gate roughly
perpendicular. A pure-pursuit reference governor tracks it:

* the drone's progress ``s`` along the path is the arc length of its closest point,
  searched only a little ahead of the previous ``s`` (monotonic, so a crossing path
  in the figure-8 does not make it jump);
* the PID position setpoint is the path point ``lead`` metres ahead of ``s``, and
  the velocity setpoint is the reference speed along the path tangent there
  (DSLPIDControl uses it in its velocity error term). The reference speed is
  ``speed`` on straights, limited before each path corner by a lateral
  acceleration ``a_lat`` (corner taken as an arc) and a braking deceleration
  ``a_brake``.

The stock DSL position loop is wrapped by :class:`TiltLimitedDSLPID`, which caps
the commanded tilt (30 deg by default); without it, the clipped PID flips at
racing speeds.

Same interface and authority as :class:`quadrl.baselines.pid.PIDController`: the
RPMs are converted to the env's normalised action and clipped to [-1, 1], i.e.
±25% hover RPM in GateRaceEnv, at the env's 48 Hz control rate.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pybullet as p
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel
from scipy.spatial.transform import Rotation

from quadrl.baselines.pid import RPM_SCALE, rpm_to_action
from quadrl.envs.gate_race_env import gate_normal

#: Best setting of the sweep in docs/racing_notes.md: the fastest that finished every run on both tracks.
PID_BEST = dict(lead=0.3, speed=2.0, a_lat=1.0, a_brake=1.0, approach=0.25, max_tilt_deg=40.0)


class TiltLimitedDSLPID(DSLPIDControl):
    """DSLPIDControl whose position loop limits the commanded tilt (a standard flight-controller setting).

    The stock position loop turns a large position / velocity error into a steep
    tilt; with ±25% RPM the motors then cannot hold both attitude and altitude and
    the drone flips. Here the horizontal part of the desired force is scaled down
    so that the commanded thrust vector is at most ``max_tilt`` from vertical
    (vertical part, i.e. altitude hold, unchanged). Everything else is the stock code.
    """

    integral_pos_e: np.ndarray  # set by DSLPIDControl.reset()

    def __init__(self, *args, max_tilt_deg: float = 30.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_tan = math.tan(math.radians(max_tilt_deg))
        self.int_bias = np.zeros(3)  # deliberate setpoint lead, kept out of the integral (no wind-up)

    def _dslPIDPositionControl(self, control_timestep, cur_pos, cur_quat, cur_vel, target_pos, target_rpy, target_vel):
        cur_rotation = np.array(p.getMatrixFromQuaternion(cur_quat)).reshape(3, 3)
        pos_e = target_pos - cur_pos
        vel_e = target_vel - cur_vel
        self.integral_pos_e = np.clip(self.integral_pos_e + (pos_e - self.int_bias) * control_timestep, -2.0, 2.0)
        self.integral_pos_e[2] = np.clip(self.integral_pos_e[2], -0.15, 0.15)
        f = (
            self.P_COEFF_FOR * pos_e
            + self.I_COEFF_FOR * self.integral_pos_e
            + self.D_COEFF_FOR * vel_e
            + np.array([0, 0, self.GRAVITY])
        )
        f[2] = max(f[2], 0.3 * self.GRAVITY)
        h = float(np.linalg.norm(f[:2]))
        if h > self.max_tan * f[2]:
            f[:2] *= self.max_tan * f[2] / h
        scalar_thrust = max(0.0, float(np.dot(f, cur_rotation[:, 2])))
        thrust = (math.sqrt(scalar_thrust / (4 * self.KF)) - self.PWM2RPM_CONST) / self.PWM2RPM_SCALE
        z_ax = f / np.linalg.norm(f)
        x_c = np.array([math.cos(target_rpy[2]), math.sin(target_rpy[2]), 0])
        y_ax = np.cross(z_ax, x_c) / np.linalg.norm(np.cross(z_ax, x_c))
        x_ax = np.cross(y_ax, z_ax)
        target_euler = Rotation.from_matrix(np.vstack([x_ax, y_ax, z_ax]).T).as_euler("XYZ", degrees=False)
        return thrust, target_euler, pos_e


class RacePIDController:
    """Pure-pursuit PID gate racer (see the module docstring); a :class:`quadrl.rollout.Controller`."""

    def __init__(
        self,
        lead: float = 0.3,
        speed: float = 1.0,
        approach: float = 0.25,
        ramp_sec: float = 1.0,
        max_tilt_deg: float | None = 30.0,
        a_lat: float = 3.0,
        a_brake: float = 3.0,
        corner_radius: float = 0.3,
        drone_model: DroneModel = DroneModel.CF2X,
        name: str | None = None,
    ):
        self.lead, self.speed, self.approach = float(lead), float(speed), float(approach)
        self.ramp_sec = float(ramp_sec)  # speed feed-forward and lead ramp in over the take-off
        self.a_lat, self.a_brake, self.corner_radius = float(a_lat), float(a_brake), float(corner_radius)
        self.pid = (
            DSLPIDControl(drone_model=drone_model)
            if max_tilt_deg is None
            else TiltLimitedDSLPID(drone_model=drone_model, max_tilt_deg=max_tilt_deg)
        )
        self.name = name or "PID racer"
        self.path: np.ndarray | None = None

    def reset(self) -> None:
        self.pid.reset()
        self.path = None

    def _build(self, env, start) -> None:
        start = np.asarray(start, float)
        # Take off vertically to the first gate's height, then follow the gates.
        pts = [start, np.array([start[0], start[1], env.gate(0)["pos"][2]])]
        for k in range(env.gates_total):
            g = env.gate(k)
            c, n = np.asarray(g["pos"], float), gate_normal(g["yaw"])
            if self.approach > 0:
                pts += [c - self.approach * n, c, c + self.approach * n]
            else:
                pts.append(c)
        pts.append(pts[-1] + 0.5 * gate_normal(env.gate(env.gates_total - 1)["yaw"]))  # run-out
        self.path = path = np.asarray(pts)
        seg = np.diff(path, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.s = 0.0
        # Speed profile: each interior vertex turning by theta is taken as an arc of radius
        # corner_radius / tan(theta / 2), flown at sqrt(a_lat * R); braking at a_brake before it.
        u = seg / np.maximum(self.seg_len, 1e-9)[:, None]
        vmax = np.full(len(path), self.speed)
        for i in range(1, len(path) - 1):
            th = float(np.arccos(np.clip(u[i - 1] @ u[i], -1.0, 1.0)))
            if th > 1e-3:
                vmax[i] = min(self.speed, np.sqrt(self.a_lat * self.corner_radius / np.tan(min(th, 3.0) / 2)))
        vmax[-1] = 0.0
        self.v_vertex = vmax

    def _speed_at(self, s: float) -> float:
        """Reference speed at arc length s: the cruise speed, capped by braking for upcoming corners."""
        v = self.speed
        for i in range(len(self.cum)):
            d = self.cum[i] - s
            if d < 0:
                continue
            if d > self.speed**2 / (2 * self.a_brake) + 1e-6:
                break
            v = min(v, float(np.sqrt(self.v_vertex[i] ** 2 + 2 * self.a_brake * d)))
        return v

    def _built_path(self) -> np.ndarray:
        if self.path is None:
            raise RuntimeError("no path yet: it is built from the env on the first act()")
        return self.path

    def _point(self, s: float) -> tuple[np.ndarray, np.ndarray]:
        path = self._built_path()
        s = float(np.clip(s, 0.0, self.cum[-1]))
        i = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg_len) - 1))
        f = (s - self.cum[i]) / max(self.seg_len[i], 1e-9)
        tangent = (path[i + 1] - path[i]) / max(self.seg_len[i], 1e-9)
        return path[i] + f * (path[i + 1] - path[i]), tangent

    def _project(self, pos: np.ndarray) -> float:
        path = self._built_path()
        best, best_s = np.inf, self.s
        window = self.s + 1.5  # only look a bit ahead of the current progress
        for i in range(len(self.seg_len)):
            if self.cum[i + 1] < self.s - 1e-9:
                continue
            if self.cum[i] > window:
                break
            a, d = path[i], path[i + 1] - path[i]
            f = float(np.clip((pos - a) @ d / max(d @ d, 1e-12), 0.0, 1.0))
            s = self.cum[i] + f * self.seg_len[i]
            if s < self.s:
                s, f = self.s, (self.s - self.cum[i]) / max(self.seg_len[i], 1e-9)
            dist = float(np.linalg.norm(a + f * d - pos))
            if dist < best:
                best, best_s = dist, s
        return max(self.s, best_s)

    def act(self, obs: np.ndarray, env: Any) -> np.ndarray:
        st = env._getDroneStateVector(0)
        pos = st[0:3]
        if self.path is None:
            self._build(env, pos)
        self.s = self._project(pos)
        t = env.step_counter / env.PYB_FREQ
        ramp = 1.0 if self.ramp_sec <= 0 else min(1.0, 0.2 + 0.8 * t / self.ramp_sec)
        target, tangent = self._point(self.s + ramp * self.lead)
        vel = ramp * self._speed_at(self.s) * tangent
        if hasattr(self.pid, "int_bias"):
            self.pid.int_bias = target - self._point(self.s)[0]
        rpm, _, _ = self.pid.computeControl(
            control_timestep=env.CTRL_TIMESTEP,
            cur_pos=pos,
            cur_quat=st[3:7],
            cur_vel=st[10:13],
            cur_ang_vel=st[13:16],
            target_pos=target,
            target_vel=vel,
        )
        action = rpm_to_action(rpm, env.HOVER_RPM, getattr(env, "ACTION_SCALE", RPM_SCALE))
        return np.clip(action, -1.0, 1.0).reshape(1, 4).astype(np.float32)
