"""Replay saved trajectories in the PyBullet viewer.

    python scripts/replay.py results/trajectories/hover_ppo_seed0.npz
    python scripts/replay.py results/trajectories/ --speed 0.5 --loop
    python scripts/replay.py a.npz b.npz --true-scale

Several trajectories play at once, one coloured drone each (same colours as the
video and web viewer). The path is drawn behind each drone as debug lines, and
targets / waypoints / gates are shown as markers. No physics is simulated: the
recorded poses are played back exactly.

``--direct`` (or a machine without a display) runs the same loop headless with
no sleeping, which is what the tests use.
"""

from __future__ import annotations

import argparse
import os
import sys
import time as _time

from quadrl import viz


def replay(
    trajs: list[dict],
    gui: bool = True,
    speed: float = 1.0,
    loop: bool = False,
    drone_scale: float = viz.DEFAULT_DRONE_SCALE,
    follow: bool = False,
    line_every: int = 2,
) -> int:
    """Play ``trajs`` back. Returns the number of frames shown."""
    import pybullet as p

    client = p.connect(p.GUI if gui else p.DIRECT)
    try:
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0, physicsClientId=client)
        scene = viz.build_scene(p, client, trajs, drone_scale=drone_scale, checker_floor=True)
        lo, hi = viz.scene_bounds(trajs)
        center = ((lo + hi) / 2).tolist()
        extent = float(max(hi - lo))
        if gui:
            p.resetDebugVisualizerCamera(max(1.2, 1.3 * extent), 30, -28, center, physicsClientId=client)
            for k, tr in enumerate(trajs):  # legend in the top-left of the 3D view
                p.addUserDebugText(
                    viz.label(tr),
                    [lo[0] - 0.3, hi[1] + 0.3, hi[2] + 0.3 - 0.12 * k],
                    textColorRGB=viz.hex_to_rgba01(viz.color_for(k))[:3],
                    textSize=1.3,
                    physicsClientId=client,
                )

        dt = 1.0 / max(int(tr["meta"].get("ctrl_freq", 30)) for tr in trajs)
        t0, t_end = min(float(tr["t"][0]) for tr in trajs), viz.duration(trajs)
        n_steps = int(round((t_end - t0) / dt)) + 1
        frames = 0
        while True:
            last = [0] * len(trajs)
            line_ids: list[int] = []
            clock_text = -1
            start = _time.perf_counter()
            for step in range(n_steps):
                t = t0 + step * dt
                for k, (d, tr) in enumerate(zip(scene["drones"], trajs)):
                    i = viz.index_at(tr, t)
                    p.resetBasePositionAndOrientation(
                        d, tr["pos"][i].tolist(), tr["quat"][i].tolist(), physicsClientId=client
                    )
                    if gui and i - last[k] >= line_every:
                        line_ids.append(
                            p.addUserDebugLine(
                                tr["pos"][last[k]].tolist(),
                                tr["pos"][i].tolist(),
                                viz.hex_to_rgba01(viz.color_for(k))[:3],
                                lineWidth=2.5,
                                physicsClientId=client,
                            )
                        )
                        last[k] = i
                if gui:
                    clock_text = p.addUserDebugText(
                        f"t = {t:4.1f} s  ({speed:g}x)",
                        [lo[0] - 0.3, hi[1] + 0.3, hi[2] + 0.45],
                        textColorRGB=[0.1, 0.1, 0.1],
                        textSize=1.3,
                        replaceItemUniqueId=clock_text,
                        physicsClientId=client,
                    )
                    if follow:
                        cam = p.getDebugVisualizerCamera(physicsClientId=client)
                        p.resetDebugVisualizerCamera(
                            cam[10],
                            cam[8],
                            cam[9],
                            trajs[0]["pos"][viz.index_at(trajs[0], t)].tolist(),
                            physicsClientId=client,
                        )
                    # real time: sleep until wall clock catches up with trajectory time / speed
                    lag = (t - t0) / speed - (_time.perf_counter() - start)
                    if lag > 0:
                        _time.sleep(lag)
                    if not p.isConnected(client):
                        return frames
                frames += 1
            if not (gui and loop):
                break
            _time.sleep(1.0)
            for lid in line_ids:
                p.removeUserDebugItem(lid, physicsClientId=client)
        if gui and not loop:
            print("done - close the window or press Ctrl+C to exit")
            try:
                while p.isConnected(client):
                    _time.sleep(0.1)
            except KeyboardInterrupt:
                pass
        return frames
    finally:
        if p.isConnected(client):
            p.disconnect(client)


def has_display() -> bool:
    return sys.platform in ("win32", "darwin") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectories", nargs="+", help=".npz files or directories of them")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed, e.g. 0.25 for slow motion")
    ap.add_argument("--loop", action="store_true", help="repeat until the window is closed")
    ap.add_argument("--follow", action="store_true", help="camera follows the first drone")
    ap.add_argument("--true-scale", action="store_true", help="draw the drone at its real size (default: 3x)")
    ap.add_argument("--direct", action="store_true", help="headless (no window), for testing")
    args = ap.parse_args(argv)

    gui = not args.direct
    if gui and not has_display():
        print("no display found - falling back to headless DIRECT mode", file=sys.stderr)
        gui = False
    trajs = viz.load_many(args.trajectories)
    import pybullet as p

    try:
        n = replay(
            trajs,
            gui=gui,
            speed=args.speed,
            loop=args.loop,
            follow=args.follow,
            drone_scale=1.0 if args.true_scale else viz.DEFAULT_DRONE_SCALE,
        )
    except (KeyboardInterrupt, p.error):  # window closed / Ctrl+C mid-playback
        if not gui:
            raise
        return
    if not gui:
        print(f"replayed {len(trajs)} trajectories, {n} frames (headless)")


if __name__ == "__main__":
    main()
