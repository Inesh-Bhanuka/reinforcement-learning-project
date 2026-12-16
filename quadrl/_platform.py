"""Process-level settings that must be applied before NumPy is imported.

Import this module (and call :func:`limit_blas_threads`) at the very top of a
training script, before anything that imports NumPy, SciPy or PyTorch. It only
uses the standard library, and ``quadrl/__init__.py`` imports nothing heavy, so
``from quadrl._platform import limit_blas_threads`` is safe there.
"""

from __future__ import annotations

import os
import sys

__all__ = ["limit_blas_threads"]


def limit_blas_threads() -> None:
    """On Windows, give every process a single OpenBLAS thread (unless the user set one).

    NumPy and SciPy each load their own OpenBLAS, which commits ~30 MB per thread up
    front: about 1 GB per process on a 16-thread CPU. With ``--subproc`` every worker
    pays that, and once the system's commit limit is hit PyBullet dies with an
    uncaught C++ exception (seen as ``EOFError`` in the parent). The envs do no heavy
    linear algebra, so one BLAS thread is enough. Subprocess workers inherit the
    variable; PyTorch's own threading is not affected. A no-op on other platforms.
    """
    if sys.platform == "win32":
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
