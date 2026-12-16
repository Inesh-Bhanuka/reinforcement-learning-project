"""Render one or more saved trajectories to a GIF and/or MP4, headless.

    python scripts/render_video.py results/trajectories/hover_ppo_seed0.npz --gif out.gif
    python scripts/render_video.py results/trajectories/ --mp4 out.mp4 --camera chase --width 960
    python scripts/render_video.py a.npz b.npz --gif cmp.gif --camera orbit --fps 15

Frames come from PyBullet's software renderer (``ER_TINY_RENDERER``, no display
needed). The trail, metre grid, target guide lines, HUD and the small
distance-to-target plot are drawn on top with Pillow. The drone is drawn ``--drone-scale``
times its real size (default 3x) so the ~10 cm Crazyflie stays visible.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quadrl import viz

SUPERSAMPLE = 2  # overlays are drawn at 2x and downsampled for smooth lines


# --------------------------------------------------------------------------- camera
class Camera:
    def __init__(self, p, width: int, height: int, fov: float = 50.0):
        self.p, self.w, self.h, self.fov = p, width, height, fov
        self.proj = p.computeProjectionMatrixFOV(fov=fov, aspect=width / height, nearVal=0.02, farVal=50.0)
        self.view = None
        self._P = np.array(self.proj).reshape(4, 4).T

    def look(self, target, distance: float, yaw: float, pitch: float):
        self.view = self.p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=list(map(float, target)),
            distance=distance,
            yaw=yaw,
            pitch=pitch,
            roll=0,
            upAxisIndex=2,
        )
        self._M = self._P @ np.array(self.view).reshape(4, 4).T

    def project(self, pts: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixel coords (N,2) and a visibility mask (in front of camera)."""
        pts = np.atleast_2d(pts)
        h = np.c_[pts, np.ones(len(pts))] @ self._M.T
        ok = h[:, 3] > 1e-6
        ndc = h[:, :3] / np.where(ok, h[:, 3], 1.0)[:, None]
        px = np.c_[(ndc[:, 0] + 1) / 2 * self.w, (1 - ndc[:, 1]) / 2 * self.h] * scale
        return px, ok


def fit_fixed(cam_fov: float, aspect: float, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, float]:
    """Look-at point and distance that frame the bounding box with some margin."""
    center = (lo + hi) / 2
    center[2] += 0.12 * (hi[2] - lo[2])  # aim a little high: the HUD covers the top-left corner
    radius = max(0.5 * float(np.linalg.norm(hi - lo)), 0.4)
    half = math.radians(cam_fov / 2) * min(1.0, aspect)
    return center, 1.45 * radius / math.sin(half)


# --------------------------------------------------------------------------- overlays
def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def draw_grid(cam: Camera, draw: ImageDraw.ImageDraw, lo, hi, s: int, step: float = 0.5):
    x0, x1 = math.floor(lo[0] - 1), math.ceil(hi[0] + 1)
    y0, y1 = math.floor(lo[1] - 1), math.ceil(hi[1] + 1)
    for v in np.arange(x0, x1 + 1e-9, step):
        major = abs(v - round(v)) < 1e-6
        seg, ok = cam.project(np.array([[v, y0, 0], [v, y1, 0]]), s)
        if ok.all():
            draw.line(
                [tuple(seg[0]), tuple(seg[1])],
                fill=(150, 155, 165, 200 if major else 90),
                width=s * (2 if major else 1),
            )
    for v in np.arange(y0, y1 + 1e-9, step):
        major = abs(v - round(v)) < 1e-6
        seg, ok = cam.project(np.array([[x0, v, 0], [x1, v, 0]]), s)
        if ok.all():
            draw.line(
                [tuple(seg[0]), tuple(seg[1])],
                fill=(150, 155, 165, 200 if major else 90),
                width=s * (2 if major else 1),
            )


def draw_trail(cam: Camera, draw: ImageDraw.ImageDraw, pos: np.ndarray, i: int, rgb, trail_steps: int, s: int):
    """Whole past path faint, the last ``trail_steps`` rows fading in."""
    if i < 1:
        return
    px, ok = cam.project(pos[: i + 1], s)
    start_recent = max(0, i - trail_steps)
    if start_recent > 0:
        pts = [tuple(q) for q, o in zip(px[: start_recent + 1], ok[: start_recent + 1]) if o]
        if len(pts) > 1:
            draw.line(pts, fill=(*rgb, 70), width=2 * s, joint="curve")
    for k in range(start_recent, i):
        if ok[k] and ok[k + 1]:
            a = int(70 + 185 * (k - start_recent + 1) / max(1, i - start_recent))
            draw.line([tuple(px[k]), tuple(px[k + 1])], fill=(*rgb, a), width=3 * s)


def draw_shadows(cam: Camera, draw: ImageDraw.ImageDraw, trajs, idxs, drone_scale: float, s: int):
    """Soft blob under each drone: a strong depth cue that the software renderer's shadows lack."""
    r = viz.CF_ARM * drone_scale * 1.1
    for tr, i in zip(trajs, idxs):
        x, y, z = tr["pos"][i]
        ring = np.array([[x + r * math.cos(a), y + r * math.sin(a), 0.0] for a in np.linspace(0, 2 * math.pi, 24)])
        px, ok = cam.project(ring, s)
        if ok.all():
            alpha = int(110 * math.exp(-max(z, 0.0) / 1.2))
            draw.polygon([tuple(q) for q in px], fill=(60, 65, 75, alpha))


def draw_target_guides(cam: Camera, draw: ImageDraw.ImageDraw, targets, s: int):
    for t in targets:
        (top, bot), ok = cam.project(np.array([t, [t[0], t[1], 0.0]]), s)
        if ok.all():
            n = 14
            for k in range(0, n, 2):  # dashed drop line
                a, b = top + (bot - top) * k / n, top + (bot - top) * (k + 1) / n
                draw.line([tuple(a), tuple(b)], fill=(230, 40, 55, 150), width=s)
            r = 4 * s
            draw.ellipse([bot[0] - r, bot[1] - r / 2, bot[0] + r, bot[1] + r / 2], outline=(230, 40, 55, 170), width=s)


def draw_hud(img: Image.Image, trajs, idxs, time: float, dists, s: int, plot: bool):
    d = ImageDraw.Draw(img, "RGBA")
    W, H = img.size
    f_big, f = font(15 * s), font(12 * s)
    pad = 8 * s
    lines = [
        (viz.label(tr), dists[k][i], viz.tilt_deg(tr)[i], viz.color_for(k))
        for k, (tr, i) in enumerate(zip(trajs, idxs))
    ]
    box_w = 230 * s
    box_h = (28 + 18 * len(lines)) * s
    d.rounded_rectangle([pad, pad, pad + box_w, pad + box_h], radius=6 * s, fill=(255, 255, 255, 215))
    d.text((pad + 8 * s, pad + 5 * s), f"t = {time:5.2f} s", fill=(25, 25, 25, 255), font=f_big)
    for k, (name, err, _tilt, col) in enumerate(lines):
        y = pad + (27 + 18 * k) * s
        d.rounded_rectangle([pad + 8 * s, y + 3 * s, pad + 18 * s, y + 13 * s], radius=2 * s, fill=viz.hex_to_rgb(col))
        d.text((pad + 24 * s, y), f"{name[:18]:<18}", fill=(25, 25, 25, 255), font=f)
        gp = viz.gates_passed(trajs[k])
        if gp is not None:  # gate race: gates passed instead of the distance to the next gate
            total = trajs[k]["meta"].get("gates_total", len(trajs[k]["meta"]["gates"]))
            d.text((pad + 140 * s, y), f"gates {gp[idxs[k]]:2d}/{total}", fill=(102, 102, 102, 255), font=f)
        else:
            d.text((pad + 140 * s, y), f"err {err:5.3f} m", fill=(102, 102, 102, 255), font=f)

    if not plot:
        return
    pw, ph = 170 * s, 74 * s
    x0, y0 = W - pw - pad, H - ph - pad
    d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=6 * s, fill=(255, 255, 255, 215))
    d.text((x0 + 6 * s, y0 + 3 * s), "distance to target [m]", fill=(102, 102, 102, 255), font=font(10 * s))
    t_end = viz.duration(trajs)
    dmax = max(0.05, max(float(dd.max()) for dd in dists))
    ix0, ix1, iy0, iy1 = x0 + 8 * s, x0 + pw - 8 * s, y0 + 18 * s, y0 + ph - 6 * s
    d.line([(ix0, iy1), (ix1, iy1)], fill=(200, 200, 200, 255), width=s)
    for k, tr in enumerate(trajs):
        xs = ix0 + (ix1 - ix0) * tr["t"] / t_end
        ys = iy1 - (iy1 - iy0) * dists[k] / dmax
        d.line(
            list(zip(xs.tolist(), ys.tolist())), fill=(*viz.hex_to_rgb(viz.color_for(k)), 255), width=max(1, s * 3 // 2)
        )
    cx = ix0 + (ix1 - ix0) * min(time, t_end) / t_end
    d.line([(cx, iy0), (cx, iy1)], fill=(25, 25, 25, 200), width=s)
    d.text((ix1 - 30 * s, iy0 - 1 * s), f"{dmax:.2f}", fill=(150, 150, 150, 255), font=font(9 * s))


# --------------------------------------------------------------------------- main render
def render_frames(
    trajs: list[dict],
    width: int = 480,
    height: int = 360,
    fps: float = 15.0,
    camera: str = "fixed",
    drone_scale: float = viz.DEFAULT_DRONE_SCALE,
    trail_sec: float = 2.0,
    hold_sec: float = 1.0,
    max_sec: float | None = None,
    plot: bool = True,
    shadows: bool = False,
):
    """Yield RGB uint8 frames (H, W, 3)."""
    import pybullet as p

    client = p.connect(p.DIRECT)
    try:
        scene = viz.build_scene(p, client, trajs, drone_scale=drone_scale)
        cam = Camera(p, width, height)
        lo, hi = viz.scene_bounds(trajs)
        center, dist = fit_fixed(cam.fov, width / height, lo, hi)
        dists = [viz.distance_to_target(tr) for tr in trajs]
        t_end = viz.duration(trajs) if max_sec is None else min(max_sec, viz.duration(trajs))
        n_frames = max(2, int(round((t_end + hold_sec) * fps)))
        trail_steps = [max(1, int(trail_sec * tr["meta"].get("ctrl_freq", 30))) for tr in trajs]
        ground_id = scene["ground"]
        drone_ids = set(scene["drones"])
        chase = None
        s = SUPERSAMPLE

        for fi in range(n_frames):
            time = min(fi / fps, t_end)
            idxs = [viz.index_at(tr, time) for tr in trajs]
            for d, tr, i in zip(scene["drones"], trajs, idxs):
                p.resetBasePositionAndOrientation(
                    d, tr["pos"][i].tolist(), tr["quat"][i].tolist(), physicsClientId=client
                )

            if camera == "chase":
                lead = trajs[0]["pos"][idxs[0]]
                chase = lead.copy() if chase is None else chase + (1 - math.exp(-1 / (fps * 0.3))) * (lead - chase)
                cam.look(chase, distance=1.1 + 0.25 * drone_scale / 3, yaw=35, pitch=-22)
            elif camera == "orbit":
                cam.look(center, distance=dist, yaw=30 + 40 * time / max(t_end, 1e-6), pitch=-20)
            else:
                cam.look(center, distance=dist, yaw=30, pitch=-20)

            _, _, rgba, _, seg = p.getCameraImage(
                width * s,
                height * s,
                viewMatrix=cam.view,
                projectionMatrix=cam.proj,
                renderer=p.ER_TINY_RENDERER,
                shadow=int(shadows),
                lightDirection=[0.4, 0.6, 2.0],
                physicsClientId=client,
            )
            base = Image.fromarray(np.asarray(rgba, dtype=np.uint8).reshape(height * s, width * s, 4)[:, :, :3])
            seg = np.asarray(seg).reshape(height * s, width * s)
            seg = np.where(seg >= 0, seg & ((1 << 24) - 1), seg)
            bg = seg < 0
            if bg.any():  # sky: soft vertical gradient instead of the renderer's flat colour
                arr = np.asarray(base).copy()
                g = np.linspace(244, 255, height * s)[:, None, None].astype(np.uint8)
                arr[bg] = np.broadcast_to(g, arr.shape)[bg]
                base = Image.fromarray(arr)

            # Ground overlay (grid + target guide feet) only where the ground is visible.
            ground_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
            gd = ImageDraw.Draw(ground_layer)
            draw_grid(cam, gd, lo, hi, s)
            draw_shadows(cam, gd, trajs, idxs, drone_scale, s)
            on_ground = (seg == ground_id).astype(np.uint8) * 255
            base.paste(
                ground_layer, (0, 0), Image.fromarray(np.minimum(np.asarray(ground_layer.split()[3]), on_ground))
            )

            # Trails + guides everywhere except over the drone bodies.
            over = Image.new("RGBA", base.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(over)
            draw_target_guides(cam, od, scene["markers"]["targets"], s)
            for k, (tr, i) in enumerate(zip(trajs, idxs)):
                draw_trail(cam, od, tr["pos"], i, viz.hex_to_rgb(viz.color_for(k)), trail_steps[k], s)
            not_drone = (~np.isin(seg, list(drone_ids))).astype(np.uint8) * 255
            alpha = Image.fromarray(np.minimum(np.asarray(over.split()[3]), not_drone))
            base.paste(over, (0, 0), alpha)

            draw_hud(base, trajs, idxs, time, dists, s, plot)
            yield np.asarray(base.resize((width, height), Image.LANCZOS))
    finally:
        p.disconnect(client)


def save_gif(frames, path: Path, fps: float, colors: int = 128):
    """Shared-palette-free GIF via Pillow quantisation (small files, no dithering noise)."""
    import imageio.v3 as iio

    q = [
        np.asarray(
            Image.fromarray(f)
            .quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            .convert("RGB")
        )
        for f in frames
    ]
    iio.imwrite(path, np.stack(q), extension=".gif", duration=int(round(1000 / fps)), loop=0)


def save_mp4(frames, path: Path, fps: float):
    import imageio.v2 as iio2

    with iio2.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=2) as w:
        for f in frames:
            w.append_data(f)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectories", nargs="+", help=".npz files or directories of them (overlaid, in colour order)")
    ap.add_argument("--gif", help="output GIF path")
    ap.add_argument("--mp4", help="output MP4 path (needs imageio-ffmpeg)")
    ap.add_argument("--width", type=int, default=480, help="frame width [px]")
    ap.add_argument("--height", type=int, default=None, help="default: 3/4 of width")
    ap.add_argument("--fps", type=float, default=15.0, help="frames per second")
    ap.add_argument("--camera", choices=["fixed", "chase", "orbit"], default="fixed", help="camera motion")
    ap.add_argument("--drone-scale", type=float, default=viz.DEFAULT_DRONE_SCALE, help="1 = true size")
    ap.add_argument("--trail", type=float, default=2.0, help="seconds of bright trail")
    ap.add_argument("--max-sec", type=float, default=None, help="only render the first N seconds")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds to hold the last frame")
    ap.add_argument("--colors", type=int, default=128, help="GIF palette size")
    ap.add_argument("--no-plot", action="store_true", help="hide the distance-to-target inset")
    ap.add_argument("--renderer-shadows", action="store_true", help="also use PyBullet's (blocky) shadow maps")
    args = ap.parse_args(argv)
    if not (args.gif or args.mp4):
        ap.error("give --gif and/or --mp4")

    trajs = viz.load_many(args.trajectories)
    height = args.height or int(round(args.width * 0.75 / 2) * 2)
    frames = list(
        render_frames(
            trajs,
            args.width,
            height,
            args.fps,
            args.camera,
            args.drone_scale,
            args.trail,
            args.hold,
            args.max_sec,
            plot=not args.no_plot,
            shadows=args.renderer_shadows,
        )
    )
    for path, saver in (
        (args.gif, lambda p_: save_gif(frames, p_, args.fps, args.colors)),
        (args.mp4, lambda p_: save_mp4(frames, p_, args.fps)),
    ):
        if path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            saver(path)
            print(f"wrote {path}  ({len(frames)} frames, {path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
