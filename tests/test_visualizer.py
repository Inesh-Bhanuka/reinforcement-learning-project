"""Fast checks for the visualisation tools (export_viewer, render_video, replay, record)."""

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from quadrl.envs import HoverEnv
from quadrl.rollout import load_trajectory, run_episode, save_trajectory

ROOT = Path(__file__).resolve().parent.parent


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HoverThrust:
    """Zero action = hover RPM: enough to get a short, valid trajectory without a model."""

    name = "Const"

    def reset(self):
        pass

    def act(self, obs, env):
        return np.zeros(env.action_space.shape, dtype=np.float32)


@pytest.fixture(scope="module")
def traj_path(tmp_path_factory):
    env = HoverEnv()
    traj = run_episode(env, HoverThrust(), seed=0, max_steps=12)
    env.close()
    traj["meta"]["waypoints"] = [[0, 0, 1], [0.5, 0, 1]]
    traj["meta"]["gates"] = [{"pos": [1.0, 0.0, 1.0], "yaw": 0.3, "size": 0.4}]
    path = tmp_path_factory.mktemp("traj") / "short.npz"
    save_trajectory(traj, path)
    return path


def test_export_viewer_json(traj_path, tmp_path):
    ev = _load_script("export_viewer")
    ev.main(
        [
            str(traj_path),
            str(traj_path),
            "--out",
            str(tmp_path / "data"),
            "--title",
            "test",
            "--standalone",
            str(tmp_path / "standalone.html"),
        ]
    )
    manifest = json.loads((tmp_path / "data" / "index.json").read_text(encoding="utf-8"))
    assert manifest["title"] == "test" and len(manifest["files"]) == 2
    assert len(set(manifest["files"])) == 2  # duplicate names get a suffix
    item = json.loads((tmp_path / "data" / manifest["files"][0]).read_text(encoding="utf-8"))
    for key in (
        "format",
        "version",
        "label",
        "controller",
        "t",
        "pos",
        "quat",
        "target",
        "dist",
        "tilt",
        "metrics",
        "waypoints",
        "gates",
        "crashed",
        "ctrl_freq",
    ):
        assert key in item, key
    n = len(item["t"])
    assert n == 12
    assert np.asarray(item["pos"]).shape == (n, 3)
    assert np.asarray(item["quat"]).shape == (n, 4)
    assert item["gates"][0]["size"] == pytest.approx(0.4)

    html = (tmp_path / "standalone.html").read_text(encoding="utf-8")
    assert 'id="quadrl-data"' in html
    assert "./vendor/three.module.min.js" not in html  # three.js is inlined, no external imports
    data = re.search(r'<script type="application/json" id="quadrl-data">(.*?)</script>', html, re.S).group(1)
    assert len(json.loads(data)["trajectories"]) == 2

    node = shutil.which("node")
    if node:  # the inlined module must still parse
        script = re.search(r'<script type="module">\n(.*)</script>', html, re.S).group(1)
        js = tmp_path / "standalone.mjs"
        js.write_text(script)
        subprocess.run([node, "--check", str(js)], check=True)


def test_export_downsamples(traj_path):
    ev = _load_script("export_viewer")
    item = ev.trajectory_to_json(load_trajectory(traj_path), max_points=5)
    assert len(item["t"]) == 5
    assert item["t"][-1] == pytest.approx(float(load_trajectory(traj_path)["t"][-1]), abs=1e-4)


def test_render_video_gif(traj_path, tmp_path):
    rv = _load_script("render_video")
    out = tmp_path / "clip.gif"
    rv.main([str(traj_path), "--gif", str(out), "--width", "96", "--fps", "10", "--hold", "0", "--no-plot"])
    from PIL import Image

    with Image.open(out) as im:
        assert im.size == (96, 72)
        assert im.n_frames > 1


def test_replay_direct(traj_path):
    rp = _load_script("replay")
    trajs = rp.viz.load_many([traj_path, traj_path])
    frames = rp.replay(trajs, gui=False)
    assert frames == len(trajs[0]["t"])
    rp.main([str(traj_path), "--direct"])


def test_record_parse_seeds_and_missing_pid(tmp_path):
    rec = _load_script("record")
    assert rec.parse_seeds(["0-2", "5,7"]) == [0, 1, 2, 5, 7]
    if importlib.util.find_spec("quadrl.baselines") is None:
        with pytest.raises(SystemExit, match="quadrl/baselines/pid.py"):
            rec.main(["--pid", "--out", str(tmp_path)])
