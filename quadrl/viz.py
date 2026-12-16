"""Helpers shared by the trajectory visualisers (replay, video, web viewer export).

Nothing here runs a policy: everything works on saved trajectories in the format
described in :mod:`quadrl.rollout`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from quadrl.rollout import load_trajectory

# Per-controller colours, assigned in this fixed order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]

# Real Crazyflie 2.x: ~92 mm motor-to-motor diagonal. Drawn bigger by default so it's visible.
CF_ARM = 0.046  # centre-to-motor distance [m]
CF_ROTOR_R = 0.023  # rotor radius [m]
DEFAULT_DRONE_SCALE = 3.0


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def hex_to_rgba01(color: str, alpha: float = 1.0) -> list[float]:
    return [v / 255 for v in hex_to_rgb(color)] + [alpha]


def color_for(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def load_many(paths: Iterable[str | Path]) -> list[dict]:
    """Load trajectories, expanding directories to their ``*.npz`` files (sorted)."""
    out = []
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("*.npz")) if p.is_dir() else [p]
        for f in files:
            traj = load_trajectory(f)
            traj["meta"].setdefault("source", f.name)
            out.append(traj)
    if not out:
        raise FileNotFoundError(f"no trajectories found in {list(map(str, paths))}")
    return out


def label(traj: dict) -> str:
    m = traj["meta"]
    s = str(m.get("controller", "?"))
    if m.get("seed") is not None:
        s += f" (seed {m['seed']})"
    return s


def distance_to_target(traj: dict) -> np.ndarray:
    return np.linalg.norm(traj["pos"] - traj["target"], axis=1)


def gates_passed(traj: dict) -> np.ndarray | None:
    """Gate-race trajectories: gates passed at each row (the target jumps at each pass), else None."""
    m = traj["meta"]
    if not m.get("gates"):
        return None
    tgt = np.asarray(traj["target"])
    jumps = np.concatenate([[0], np.any(np.abs(np.diff(tgt, axis=0)) > 1e-6, axis=1).astype(int)])
    count = np.cumsum(jumps)
    if m.get("finished"):
        count[-1] += 1  # the last pass ends the episode without moving the target
    return count


def tilt_deg(traj: dict) -> np.ndarray:
    """Angle between body z-axis and world z-axis, in degrees."""
    r, p = traj["rpy"][:, 0], traj["rpy"][:, 1]
    return np.degrees(np.arccos(np.clip(np.cos(r) * np.cos(p), -1.0, 1.0)))


def duration(trajs: list[dict]) -> float:
    return max(float(t["t"][-1]) for t in trajs)


def index_at(traj: dict, time: float) -> int:
    """Row of ``traj`` to show at wall time ``time`` (clamped to the last row)."""
    i = int(np.searchsorted(traj["t"], time, side="right")) - 1
    return int(np.clip(i, 0, len(traj["t"]) - 1))


def markers(trajs: list[dict]) -> dict:
    """Distinct targets, waypoints and gates across all trajectories."""
    pts: list[tuple] = []
    for tr in trajs:
        for row in np.unique(np.round(tr["target"], 4), axis=0):
            pts.append(tuple(float(v) for v in row))
        for w in tr["meta"].get("waypoints") or []:
            pts.append(tuple(float(v) for v in w))
    targets = sorted(set(pts), key=pts.index)
    gates, seen = [], set()
    for tr in trajs:
        for g in tr["meta"].get("gates") or []:
            key = (tuple(np.round(g["pos"], 4)), round(float(g.get("yaw", 0.0)), 4))
            if key not in seen:
                seen.add(key)
                gates.append(
                    {
                        "pos": [float(v) for v in g["pos"]],
                        "yaw": float(g.get("yaw", 0.0)),
                        "size": float(g.get("size", 0.5)),
                    }
                )
    return {"targets": [list(p) for p in targets], "gates": gates}


def scene_bounds(trajs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    pts = [t["pos"] for t in trajs] + [t["target"] for t in trajs]
    m = markers(trajs)
    for g in m["gates"]:
        pts.append(np.asarray([g["pos"]]) + np.array([[0, 0, g["size"] / 2], [0, 0, -g["size"] / 2]]))
    allp = np.concatenate(pts, axis=0)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    lo[2] = min(lo[2], 0.0)
    return lo, hi


# --------------------------------------------------------------------------- PyBullet scene
def quad_visual(p, client: int, color: str, scale: float = DEFAULT_DRONE_SCALE) -> int:
    """Visual-only multibody: body + 4 arms (X layout) + 4 rotors, in ``color``. Returns body id."""
    a, rr = CF_ARM * scale, CF_ROTOR_R * scale
    body_rgba = [0.15, 0.15, 0.17, 1.0]
    col = hex_to_rgba01(color)
    types, half, radii, lengths, rgbas, poss, orns = [], [], [], [], [], [], []

    def add(t, h=(0, 0, 0), r=0.0, ln=0.0, rgba=body_rgba, pos=(0, 0, 0), orn=(0, 0, 0, 1)):
        types.append(t)
        half.append(list(h))
        radii.append(r)
        lengths.append(ln)
        rgbas.append(list(rgba))
        poss.append(list(pos))
        orns.append(list(orn))

    add(p.GEOM_BOX, h=(0.35 * a, 0.25 * a, 0.12 * a), rgba=col)  # body, coloured
    for yaw in (math.pi / 4, -math.pi / 4):  # two crossed arms
        add(p.GEOM_BOX, h=(a, 0.06 * a, 0.04 * a), orn=p.getQuaternionFromEuler([0, 0, yaw]))
    for k, deg in enumerate((45, -45, 135, -135)):  # rotors; front pair coloured
        ang = math.radians(deg)
        add(
            p.GEOM_CYLINDER,
            r=rr,
            ln=0.04 * a,
            rgba=col if k < 2 else [0.85, 0.85, 0.88, 1],
            pos=(a * math.cos(ang), a * math.sin(ang), 0.08 * a),
        )
    # pybullet's createVisualShapeArray takes only one colour; build one link per part instead.
    vis = [
        p.createVisualShape(
            t,
            halfExtents=h,
            radius=r,
            length=ln,
            rgbaColor=c,
            visualFramePosition=ps,
            visualFrameOrientation=o,
            physicsClientId=client,
        )
        for t, h, r, ln, c, ps, o in zip(types, half, radii, lengths, rgbas, poss, orns)
    ]
    n = len(vis) - 1
    return p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=vis[0],
        baseCollisionShapeIndex=-1,
        linkMasses=[0] * n,
        linkCollisionShapeIndices=[-1] * n,
        linkVisualShapeIndices=vis[1:],
        linkPositions=[[0, 0, 0]] * n,
        linkOrientations=[[0, 0, 0, 1]] * n,
        linkInertialFramePositions=[[0, 0, 0]] * n,
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
        linkParentIndices=[0] * n,
        linkJointTypes=[p.JOINT_FIXED] * n,
        linkJointAxis=[[0, 0, 1]] * n,
        physicsClientId=client,
    )


def sphere_marker(p, client: int, pos, radius: float, rgba) -> int:
    vs = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=list(rgba), physicsClientId=client)
    return p.createMultiBody(
        baseMass=0, baseVisualShapeIndex=vs, baseCollisionShapeIndex=-1, basePosition=list(pos), physicsClientId=client
    )


def gate_frame(p, client: int, gate: dict, rgba=(0.95, 0.45, 0.19, 1.0), bar: float = 0.04) -> int:
    """Square gate: ``size`` is the inner opening, centred on ``pos``, normal along +x rotated by ``yaw``."""
    s = gate["size"] / 2
    parts = [
        ((0, 0, s + bar / 2), (bar / 2, s + bar, bar / 2)),
        ((0, 0, -s - bar / 2), (bar / 2, s + bar, bar / 2)),
        ((0, s + bar / 2, 0), (bar / 2, bar / 2, s)),
        ((0, -s - bar / 2, 0), (bar / 2, bar / 2, s)),
    ]
    vis = [
        p.createVisualShape(
            p.GEOM_BOX, halfExtents=h, rgbaColor=list(rgba), visualFramePosition=ps, physicsClientId=client
        )
        for ps, h in parts
    ]
    n = len(vis) - 1
    return p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=vis[0],
        baseCollisionShapeIndex=-1,
        basePosition=gate["pos"],
        baseOrientation=p.getQuaternionFromEuler([0, 0, gate["yaw"]]),
        linkMasses=[0] * n,
        linkCollisionShapeIndices=[-1] * n,
        linkVisualShapeIndices=vis[1:],
        linkPositions=[[0, 0, 0]] * n,
        linkOrientations=[[0, 0, 0, 1]] * n,
        linkInertialFramePositions=[[0, 0, 0]] * n,
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * n,
        linkParentIndices=[0] * n,
        linkJointTypes=[p.JOINT_FIXED] * n,
        linkJointAxis=[[0, 0, 1]] * n,
        physicsClientId=client,
    )


def build_scene(
    p,
    client: int,
    trajs: list[dict],
    drone_scale: float = DEFAULT_DRONE_SCALE,
    checker_floor: bool = False,
    ground_rgba=(0.93, 0.94, 0.95, 1.0),
) -> dict:
    """Ground, target/waypoint spheres, gates and one coloured quad per trajectory.

    ``checker_floor`` uses pybullet_data's plane.urdf (nicer in the GUI); otherwise a plain
    light floor (compresses well in GIFs; the video script draws its own metre grid).
    """
    if checker_floor:
        import pybullet_data

        ground = p.loadURDF(str(Path(pybullet_data.getDataPath()) / "plane.urdf"), physicsClientId=client)
    else:
        gvs = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[6, 6, 0.005], rgbaColor=list(ground_rgba), physicsClientId=client
        )
        ground = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=gvs,
            baseCollisionShapeIndex=-1,
            basePosition=[0, 0, -0.005],
            physicsClientId=client,
        )
    m = markers(trajs)
    target_ids = [sphere_marker(p, client, t, 0.03, (0.9, 0.16, 0.22, 0.9)) for t in m["targets"]]
    gate_ids = [gate_frame(p, client, g) for g in m["gates"]]
    drones = []
    for i, tr in enumerate(trajs):
        d = quad_visual(p, client, color_for(i), drone_scale)
        p.resetBasePositionAndOrientation(d, tr["pos"][0].tolist(), tr["quat"][0].tolist(), physicsClientId=client)
        drones.append(d)
    return {"ground": ground, "targets": target_ids, "gates": gate_ids, "drones": drones, "markers": m}
