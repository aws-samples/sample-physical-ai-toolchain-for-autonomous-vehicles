"""The comfort measures of scripts/ego_motion.py, on made-up poses of exact motions."""

import math

import pytest

from helpers import ROOT, load_module

EM = load_module("ego_motion_test", ROOT / "scripts/ego_motion.py")
S = 1_000_000  # us


def _poses(f, seconds: float, step_us: int = 100_000, start_us: int = 0) -> list[tuple]:
    """(t_us, x, y, yaw) of f(t) = (x, y, yaw) every step_us over [start_us, start_us + seconds]."""
    n = round(seconds * S / step_us)
    return [(start_us + i * step_us, *f(start_us / S + i * step_us / S)) for i in range(n + 1)]


def test_constant_acceleration_gives_its_rms_and_no_jerk_and_a_coarse_step_has_no_jerk():
    h = 0.3
    go = EM.window(_poses(lambda t: (t * t * math.cos(h), t * t * math.sin(h), h), 10), 0, 10 * S)
    m = go["measures"]
    assert (go["estimator"], go["rms"], go["step_ms"], go["parts"]) == ("poses", "unweighted", 100.0, 1)
    assert (m["acc_lon_rms_mps2"], m["acc_lat_rms_mps2"], m["decel_peak_mps2"], m["jerk_lon_rms_mps3"]) == (
        pytest.approx(2.0),
        pytest.approx(0.0, abs=1e-6),
        0.0,
        pytest.approx(0.0, abs=1e-6),
    )
    stop = EM.window(_poses(lambda t: (30 * t - 1.5 * t * t, 0.0, 0.0), 10), 0, 10 * S)["measures"]
    assert (stop["acc_lon_rms_mps2"], stop["decel_peak_mps2"]) == (pytest.approx(3.0), pytest.approx(3.0))
    coarse = EM.window(_poses(lambda t: (t * t, 0.0, 0.0), 10, 500_000), 0, 10 * S)
    assert coarse["step_ms"] == 500.0 and coarse["measures"]["jerk_lon_rms_mps3"] is None
    assert coarse["measures"]["acc_lon_rms_mps2"] == pytest.approx(2.0)


def test_a_sine_yaw_gives_its_reversals_and_a_gap_splits_the_series():
    """A jump across a gap never reads as an acceleration."""
    weave = lambda v: lambda t: (v * t, 0.0, 0.05 * math.sin(2 * math.pi * 0.25 * t))  # noqa: E731
    rate = EM.window(_poses(weave(10.0), 60), 0, 60 * S)["measures"]["yaw_reversals_per_min"]
    assert rate == pytest.approx(30, abs=1)
    assert EM.window(_poses(weave(0.0), 60), 0, 60 * S)["measures"]["yaw_reversals_per_min"] is None
    first = _poses(lambda t: (t * t, 0.0, 0.0), 5)
    second = [(t, x + 100.0, y, w) for t, x, y, w in _poses(lambda t: (t * t, 0.0, 0.0), 4, start_us=6 * S)]
    got = EM.window(first + second, 0, 10 * S)
    assert got["parts"] == 2 and got["measures"]["acc_lon_rms_mps2"] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="finite"):
        EM.window([(0, math.nan, 0.0, 0.0), (S, 1.0, 0.0, 0.0)], 0, S)


def test_a_driver_against_log_pair_is_measured_alike_on_the_window_both_cover():
    """A log clock that runs a little slow keeps the jerk."""
    f = lambda t: (0.75 * t * t + 3 * t, 0.2 * math.sin(t), 0.02 * math.cos(t))  # noqa: E731
    log, driver = _poses(f, 8, 50_000), _poses(f, 10, start_us=S)
    p = EM.pair(driver, log, 0, 20 * S)
    assert (p["estimator"], p["step_ms"], p["window_us"], p["parts"]) == ("poses", 100.0, [S, 8 * S], 1)
    assert p["driver"] == p["log"] and p["driver"]["acc_lon_rms_mps2"] == pytest.approx(1.5, abs=0.01)
    alone = EM.window(log, S, 8 * S)
    assert alone["step_ms"] == 50.0 and alone["measures"] != p["log"]
    assert EM.pair(driver, log, 9 * S, 10 * S) is None  # no window that both cover
    drift = EM.pair(driver, _poses(f, 8, 100_050), 0, 20 * S)
    assert drift["step_ms"] == 100.05
    assert drift["driver"]["jerk_lon_rms_mps3"] is not None and drift["log"]["jerk_lon_rms_mps3"] is not None


def test_measured_accelerations_give_the_acceleration_measures():
    acc = EM.from_acceleration([(i * 100_000, -2.0, 0.5) for i in range(50)], 0, 10 * S)
    assert (acc["acc_lon_rms_mps2"], acc["acc_lat_rms_mps2"], acc["decel_peak_mps2"], acc["jerk_lon_rms_mps3"]) == (
        pytest.approx(2.0),
        pytest.approx(0.5),
        pytest.approx(2.0),
        pytest.approx(0.0),
    )
    assert "yaw_reversals_per_min" not in acc and EM.checked(acc, EM.ACCEL_MEASURES) is not None
    assert EM.checked({**acc, "acc_lon_rms_mps2": "2"}, EM.ACCEL_MEASURES) is None
