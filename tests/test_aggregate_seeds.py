"""Formatting and aggregation helpers of scripts/aggregate_seeds.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "aggregate_seeds", Path(__file__).resolve().parent.parent / "scripts" / "aggregate_seeds.py"
)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)


def test_mean_std_uses_sample_std_and_skips_missing():
    m, s, n = agg.mean_std([1.0, None, 3.0, float("nan"), 5.0])
    assert n == 3 and m == pytest.approx(3.0) and s == pytest.approx(2.0)  # ddof=1
    assert agg.mean_std([4.0]) == (4.0, 0.0, 1)
    assert agg.mean_std([None]) == (None, None, 0)


def test_fmt_ms_reports_missing_seeds():
    assert agg.fmt_ms([0.5, 1.0, 1.0], nd=0, scale=100, unit="%") == "83 ± 29%"
    assert agg.fmt_ms([0.5, None], nd=0, scale=100, unit="%") == "50 ± 0% (1/2 seeds)"
    assert agg.fmt_ms([10.0, None, 12.0]) == "11.00 ± 1.41 (2/3 seeds)"
    assert agg.fmt_ms([None, None]) == "–"


def test_band_uses_common_steps_only():
    xs, m, lo, hi = agg.band([{250: 0.0, 500: 1.0, 750: 0.5}, {250: 0.5, 500: 0.5}])
    np.testing.assert_array_equal(xs, [250, 500])
    np.testing.assert_allclose(m, [0.25, 0.75])
    np.testing.assert_allclose(lo, [0.0, 0.5])
    np.testing.assert_allclose(hi, [0.5, 1.0])


def test_int_keys_round_trip():
    assert agg._int_keys({"1": {"250000": 0.5}, "ft": {"0": 1}}) == {1: {250000: 0.5}, "ft": {0: 1}}
