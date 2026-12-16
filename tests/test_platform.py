"""The Windows OpenBLAS guard must run before NumPy is imported in every training script."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from quadrl import _platform

ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPTS = sorted((ROOT / "scripts").glob("train_*.py"))
HEAVY = ("numpy", "scipy", "torch", "stable_baselines3", "gymnasium", "pybullet", "gym_pybullet_drones")


def test_importing_the_guard_does_not_import_numpy():
    code = "import sys, quadrl._platform; sys.exit('numpy' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_limit_blas_threads_only_on_windows(monkeypatch):
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setattr(_platform.sys, "platform", "linux")
    _platform.limit_blas_threads()
    assert "OPENBLAS_NUM_THREADS" not in _platform.os.environ
    monkeypatch.setattr(_platform.sys, "platform", "win32")
    _platform.limit_blas_threads()
    assert _platform.os.environ["OPENBLAS_NUM_THREADS"] == "1"
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")  # a user's own setting wins
    _platform.limit_blas_threads()
    assert _platform.os.environ["OPENBLAS_NUM_THREADS"] == "4"


@pytest.mark.parametrize("script", TRAIN_SCRIPTS, ids=lambda p: p.name)
def test_training_scripts_limit_blas_before_heavy_imports(script):
    guard_line = None
    for node in ast.parse(script.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Expr) and "limit_blas_threads()" in ast.unparse(node):
            guard_line = node.lineno
            break
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert not any(n.split(".")[0] in HEAVY for n in names), f"{script.name}: {names} before the guard"
    assert guard_line is not None, f"{script.name} does not call limit_blas_threads()"
