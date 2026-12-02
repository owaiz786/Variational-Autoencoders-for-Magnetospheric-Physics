import numpy as np
import pandas as pd

from solarstorm.storm import binary_metrics, select_threshold, storm_onsets
from solarstorm.windows import gather, window_ends


def test_window_ends_skips_invalid():
    valid = np.array([1, 1, 1, 0, 1, 1, 1, 1], bool)
    assert list(window_ends(valid, 3)) == [2, 6, 7]


def test_gather_shape_and_values():
    X = np.arange(20, dtype=np.float32).reshape(10, 2)
    w = gather(X, np.array([4, 9]), 3)
    assert w.shape == (2, 3, 2)
    assert w[0, -1, 0] == X[4, 0] and w[1, 0, 0] == X[7, 0]


def test_storm_onsets_requires_quiet_period():
    idx = pd.date_range("2024-01-01", periods=60, freq="h")
    dst = pd.Series(-10.0, index=idx)
    dst.iloc[30:36] = -80          # one clean onset at t=30
    dst.iloc[45:47] = -80          # too soon after a storm? (quiet gap = 9 h < 12) -> not an onset
    on = storm_onsets(dst, -50, quiet_hours=12)
    assert list(on) == [idx[30]]


def test_metrics_definitions():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([.9, .2, .8, .1, .1, .1, .1, .1, .1, .1])
    m = binary_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 7)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert abs(m["false_alarm_rate_pofd"] - 1 / 8) < 1e-9
    assert abs(m["false_alarm_ratio"] - 0.5) < 1e-9


def test_threshold_selection_prefers_good_separation():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(50), np.zeros(950)].astype(int)
    p = np.r_[rng.uniform(.6, 1, 50), rng.uniform(0, .5, 950)]
    th = select_threshold(y, p, "max_f1", 1.0, 0.02)
    m = binary_metrics(y, p, th)
    assert m["recall"] > 0.9 and m["precision"] > 0.9


def test_dscovr_reduction_to_5min():
    from solarstorm.data import dscovr_frame
    idx = pd.date_range("2024-05-10 00:00:01", periods=3600, freq="s")      # one hour of 1-s data
    b = np.tile([1.0, -2.0, 3.0], (3600, 1))
    b[1000:1010] = -1e31                                                      # fill values -> NaN
    df = dscovr_frame(idx, b, "gse", 5)
    assert list(df.columns) == ["d_bx", "d_by", "d_bz", "d_bt"]
    assert np.allclose(df["d_bz"].dropna(), 3.0) and np.allclose(df["d_bt"].dropna(), np.sqrt(14))
    assert (df.index[1] - df.index[0]) == pd.Timedelta(minutes=5)
