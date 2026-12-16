"""Behavioural regression check: committed policies and baselines must fly exactly as before.

Rolls out every case of ``scripts/dev/regression_snapshot.py`` for a few control steps
and compares observations, actions, rewards and termination flags with the stored
reference (``tests/data/regression_fast.npz``). Bit-identical on the machine that
recorded it; the small tolerance only absorbs BLAS / CPU differences elsewhere.
Regenerate (only after an *intended* behaviour change) with::

    python scripts/dev/regression_snapshot.py --fast --no-models --arrays tests/data/regression_fast.npz
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "tests" / "data" / "regression_fast.npz"

_spec = importlib.util.spec_from_file_location(
    "regression_snapshot", ROOT / "scripts" / "dev" / "regression_snapshot.py"
)
snap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(snap)

with np.load(REFERENCE) as _ref:
    REF = {k: _ref[k] for k in _ref.files}
CASES = sorted({k.split("/")[0] for k in REF})


def test_reference_covers_every_case():
    assert set(CASES) == set(snap._cases())


@pytest.mark.parametrize("case", CASES)
def test_rollout_matches_reference(case):
    got = snap.run_case(snap._cases()[case], snap.FAST_STEPS)
    np.testing.assert_array_equal(got["done"], REF[f"{case}/done"])
    for key in ("obs", "action", "reward"):
        np.testing.assert_allclose(got[key], REF[f"{case}/{key}"], rtol=1e-6, atol=1e-6, err_msg=f"{case}/{key}")
