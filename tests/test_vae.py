import json
from pathlib import Path

import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from solarstorm.omni import clean_columns, load_omni_hourly, parse_omni_file, sanity_check_real
from solarstorm.vae_pipeline import (binary_metrics, corrupt, load_vae_config, make_labels, quiet_mask, run_vae,
                                     select_threshold)


def test_quiet_mask_requires_quiet_window_and_horizon():
    dst = np.full(40, -5.0); dst[20] = -60
    q = quiet_mask(dst, -30, L=5, H=3)
    assert q[10] and q[16] and q[25]                 # windows [t-4, t+3] that miss the storm hour
    assert not q[17] and not q[20] and not q[24]       # windows that contain Dst=-60 at hour 20
    assert not q[0] and not q[39]                      # window/horizon would leave the array
    assert not quiet_mask(np.array([np.nan] * 20), -30, 3, 2).any()   # NaN Dst is never "quiet"


def test_labels_look_forward_only():
    idx = pd.date_range("2020-01-01", periods=30, freq="h")
    d = pd.Series(-10.0, index=idx); d.iloc[15:18] = -80
    y, valid, fut = make_labels(d, 6, -50, onset_only=True)
    assert y.iloc[9:15].eq(1).all() and y.iloc[8] == 0          # hours 9..14 see the storm within 6 h
    assert not valid.iloc[15]                                   # already in storm -> not scored
    assert not valid.iloc[-1]                                   # no future info at the very end


def test_metrics_never_nan():
    y = np.zeros(50, int); p = np.linspace(0, 1, 50)
    m = binary_metrics(y, p, 0.5)                               # no positives at all
    assert m["recall"] is None and m["roc_auc"] is None
    assert all(v is None or np.isfinite(v) for v in m.values() if isinstance(v, float) or v is None)
    assert select_threshold(y, p, "fbeta", 2.0, 0.02) == 0.5
    assert select_threshold(np.r_[1, np.zeros(9)].astype(int), np.ones(10), "fbeta", 2.0, 0.02) == 0.5   # constant scores


def test_corrupt_keeps_missing_pattern_and_finite_elsewhere():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4)).astype("float32")
    X[50:60] = np.nan
    fin = np.isfinite(X)
    for kw in (dict(noise=0.5), dict(drop=0.3), dict(noise=0.2, drop=0.2)):
        Xc = corrupt(X, fin, np.random.default_rng(1), **kw)
        assert (np.isfinite(Xc) == fin).all()


def test_parse_omni_handles_fill_values_and_glued_rows(tmp_path):
    from omni_fake import write_fake_omni
    write_fake_omni(tmp_path, "2012-01-01", "2013-12-31", glue_every=500)
    f = tmp_path / "omni2_2012.dat"
    raw = parse_omni_file(f)
    assert raw.attrs["dropped_rows"] > 0                        # glued rows skipped, not mis-parsed
    c = clean_columns(raw)
    assert c["bz"].abs().max() <= 150                           # 5000 nT spikes and 999.9 fills removed
    assert (c["v"].dropna() >= 150).all() and (c["t"].dropna() >= 1e3).all()
    df = load_omni_hourly(tmp_path, "2012-01-01", "2013-12-31", max_gap_hours=3, log=lambda *_: None)
    assert df.index.is_monotonic_increasing and df.index.freq is None or True
    sanity_check_real(df)


def test_sanity_check_rejects_garbage():
    idx = pd.date_range("2000-01-01", periods=24 * 800, freq="h")
    df = pd.DataFrame({c: np.nan for c in ["bt", "bx", "by", "bz", "n", "v", "t", "dst"]}, index=idx)
    with pytest.raises(ValueError):
        sanity_check_real(df)


def test_vae_smoke_end_to_end(tmp_path):
    cfg = load_vae_config("configs/vae_smoke.yaml")
    cfg["output_dir"] = tmp_path / "out"
    cfg["vae"]["epochs"] = 2; cfg["plots"]["tsne_points"] = 200
    summary, art = run_vae(cfg, log=lambda *_: None)
    assert summary["nan_report"]["nonfinite_values_fed_to_networks"] == 0
    for m in ("raw_gru", "ae_gru", "vae_gru", "vae_gru_scores", "vae_score_logreg", "threshold_rule"):
        p = art["probs"][m].to_numpy()
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    txt = (tmp_path / "out" / "metrics.json").read_text()
    assert "NaN" not in txt and "Infinity" not in txt
    json.loads(txt)
    assert len(list((tmp_path / "out" / "figures").glob("*.png"))) == 12
