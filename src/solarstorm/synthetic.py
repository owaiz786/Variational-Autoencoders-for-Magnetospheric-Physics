"""Synthetic solar-wind generator so the whole pipeline can be smoke-tested offline (CI).

NOT physics-grade: AR(1) background + CME-like bursts (southward Bz, faster/denser wind),
Dst from the Burton et al. (1975) ring-current equation. Metrics on this data mean nothing;
it only proves the code runs end to end.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter


def make_synthetic(cfg, seed=0):
    d = cfg["data"]
    rng = np.random.default_rng(seed)
    step = d["cadence_min"]
    idx = pd.date_range(pd.Timestamp(d["start"]) + pd.Timedelta(minutes=step),
                        pd.Timestamp(d["end"]) + pd.Timedelta(days=1), freq=f"{step}min")
    T = len(idx)
    per_h = 60 // step

    def ar1(phi, sig):
        return lfilter([1], [1, -phi], rng.normal(0, sig, T))

    prof = np.zeros(T)           # CME envelope 0..1
    sign_bz = np.zeros(T)
    n_events = int(T / (365 * 24 * per_h) * 14) + 1
    for s in rng.integers(0, T - 1, n_events):
        dur = int(rng.integers(10, 36) * per_h)
        amp = float(rng.lognormal(0, 0.6))
        t = np.arange(dur)
        env = amp * np.sin(np.pi * t / dur) ** 2
        e = min(T, s + dur)
        prof[s:e] = np.maximum(prof[s:e], env[: e - s])
        sign_bz[s:e] = rng.choice([-1.0, 1.0], p=[0.7, 0.3])

    bx, by = ar1(0.98, 0.5) + 2 * prof, ar1(0.98, 0.5)
    bz = ar1(0.97, 0.5) + sign_bz * 9 * prof
    bt = np.sqrt(bx ** 2 + by ** 2 + bz ** 2) + 4 * prof
    v = 400 + 12 * ar1(0.995, 1.0) + 260 * prof
    n = np.clip(5 + 0.3 * bt + ar1(0.98, 0.3) + 8 * prof, 0.5, None)
    logT = 4.9 + 0.0012 * (v - 400) + ar1(0.99, 0.02)

    dst_state, dst = 0.0, np.zeros(T)
    for i in range(T):                      # Burton equation, dt = step minutes
        vbs = v[i] * max(-bz[i], 0) * 1e-3
        q = -4.4 * max(vbs - 0.49, 0)
        dst_state += (q - dst_state / 7.7) * step / 60.0
        dst[i] = dst_state
    dst += rng.normal(0, 1.5, T)

    lag = 4
    sh = lambda a: np.roll(a, lag)
    df = pd.DataFrame({
        "d_bx": sh(bx) + rng.normal(0, .3, T), "d_by": sh(by) + rng.normal(0, .3, T),
        "d_bz": sh(bz) + rng.normal(0, .3, T), "d_bt": sh(bt) + rng.normal(0, .3, T),
        "w_bx": bx, "w_by": by, "w_bz": bz, "w_bt": bt, "w_n": n, "w_v": v, "w_t": 10 ** logT}, index=idx)
    drop = rng.random(T) < 0.004
    df.loc[drop, :] = np.nan
    df.index.name = "time"
    hourly = pd.Series(dst, index=idx).resample("1h", label="right", closed="right").mean()
    hourly = hourly.to_frame("dst")
    hourly.index.name = "time"
    return df, hourly


def write_synthetic(cfg):
    df, dst = make_synthetic(cfg, cfg["train"]["seed"])
    p = cfg["data"]["processed_dir"]
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "merged_5min.parquet")
    dst.to_parquet(p / "dst_hourly.parquet")
    return df, dst
