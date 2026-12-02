"""Hourly L1 solar-wind + Dst table for the VAE pipeline (NASA OMNI2, which merges ACE / Wind / DSCOVR).

Why OMNI2 hourly?  One small file per year (~5 MB) holds IMF, plasma and Dst together, so the whole
2000-2024 record is ~120 MB instead of the ~20 GB of 1-second DSCOVR CDFs.  It also removes every CDF
variable-name problem from the loading path.  (OMNI solar-wind values are already time-shifted to the
bow-shock nose, so "lead time" below is measured from bow-shock arrival, not from the L1 spacecraft.)

NaN policy (this is what keeps training free of NaN):
  1. fill values (999.9, 9999999, 99999, ...) and unphysical values are turned into NaN *once, here*;
  2. gaps of <= `max_gap_hours` are linearly interpolated, longer gaps stay NaN;
  3. every model window must be completely finite, otherwise that row is dropped (never imputed);
  4. the pipeline asserts that nothing non-finite ever reaches a network.
"""
from __future__ import annotations
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

OMNI_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"

# 0-based column in omni2_YYYY.dat -> (name, fill value, (min valid, max valid))
OMNI_COLS = {
    0: ("year", None, None), 1: ("doy", None, None), 2: ("hour", None, None),
    8: ("bt", 999.9, (0.0, 150.0)),          # |B| average, nT
    12: ("bx", 999.9, (-150.0, 150.0)),      # Bx GSE/GSM, nT
    15: ("by", 999.9, (-150.0, 150.0)),      # By GSM, nT
    16: ("bz", 999.9, (-150.0, 150.0)),      # Bz GSM, nT
    22: ("t", 9999999.0, (1e3, 5e6)),        # proton temperature, K
    23: ("n", 999.9, (0.05, 300.0)),         # proton density, cm^-3
    24: ("v", 9999.0, (150.0, 2500.0)),      # flow speed, km/s
    40: ("dst", 99999.0, (-900.0, 300.0)),   # Dst, nT
}
SW_COLS = ["bt", "bx", "by", "bz", "n", "v", "t"]

_session = None


def _sess() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1.5,
                                                          status_forcelist=(429, 500, 502, 503, 504))))
        s.headers["User-Agent"] = "solarstorm-research/0.2"
        _session = s
    return _session


def download_omni(raw_dir, start, end, log=print) -> list[Path]:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for y in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        dest = raw_dir / f"omni2_{y}.dat"
        if not (dest.exists() and dest.stat().st_size > 10_000):
            url = OMNI_URL.format(year=y)
            log(f"  downloading {url}")
            try:
                r = _sess().get(url, timeout=120)
                r.raise_for_status()
            except Exception as e:
                raise RuntimeError(f"Could not download {url} ({e}). Check the internet connection, or download omni2_{y}.dat "
                                   f"manually into {raw_dir}/ (files are cached), or set data.source: synthetic.") from e
            if len(r.content) < 10_000 or b"<html" in r.content[:300].lower():
                raise RuntimeError(f"{url} did not return an OMNI data file (got {len(r.content)} bytes). The archive layout may have changed.")
            dest.write_bytes(r.content)
        out.append(dest)
    return out


def parse_omni_file(path) -> pd.DataFrame:
    """Parse one omni2_YYYY.dat. Rows whose token count differs from the file's modal count (glued fields) are dropped."""
    rows = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    lens = pd.Series([len(r) for r in rows])
    modal = int(lens.mode().iloc[0])
    need = max(OMNI_COLS) + 1
    if modal < need:
        raise ValueError(f"{path}: rows have {modal} columns, expected >= {need}. Not an OMNI2 hourly file?")
    keep = [r for r in rows if len(r) == modal]
    a = np.array([[r[i] for i in OMNI_COLS] for r in keep], dtype="float64")
    df = pd.DataFrame(a, columns=[v[0] for v in OMNI_COLS.values()])
    df.attrs["dropped_rows"] = len(rows) - len(keep)
    return df


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Fill values and unphysical values -> NaN. Returns a frame indexed by interval-END time."""
    out = pd.DataFrame(index=df.index)
    for _, (name, fill, rng) in OMNI_COLS.items():
        if fill is None:
            continue
        a = df[name].to_numpy(dtype="float64").copy()
        a[~np.isfinite(a)] = np.nan
        a[a >= 0.999 * fill] = np.nan
        lo, hi = rng
        a[(a < lo) | (a > hi)] = np.nan
        out[name] = a
    start = (pd.to_datetime(df["year"].astype(int).astype(str), format="%Y")
             + pd.to_timedelta(df["doy"].astype(int) - 1, unit="D") + pd.to_timedelta(df["hour"].astype(int), unit="h"))
    out.index = pd.DatetimeIndex(start + pd.Timedelta(hours=1), name="time")   # interval-end stamp
    return out


def load_omni_hourly(raw_dir, start, end, max_gap_hours=3, log=print) -> pd.DataFrame:
    files = sorted(Path(raw_dir).glob("omni2_*.dat"))
    files = [f for f in files if pd.Timestamp(start).year <= int(re.findall(r"(\d{4})", f.name)[0]) <= pd.Timestamp(end).year]
    if not files:
        raise FileNotFoundError(f"No omni2_*.dat files in {raw_dir}")
    parts, dropped = [], 0
    for f in files:
        raw = parse_omni_file(f)
        dropped += raw.attrs.get("dropped_rows", 0)
        parts.append(clean_columns(raw))
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    full = pd.date_range(pd.Timestamp(start) + pd.Timedelta(hours=1), pd.Timestamp(end) + pd.Timedelta(days=1), freq="1h")
    df = df.reindex(full)
    df.index.name = "time"
    if dropped:
        log(f"  note: {dropped} malformed OMNI rows were skipped (treated as missing)")
    return fill_short_gaps(df, max_gap_hours)


def fill_short_gaps(df: pd.DataFrame, max_gap_hours: int) -> pd.DataFrame:
    sw = df[[c for c in SW_COLS if c in df.columns]].interpolate(limit=max_gap_hours, limit_area="inside")
    out = df.copy()
    out[sw.columns] = sw
    return out          # Dst is NOT interpolated: it is a label source, a missing label must stay missing


def sanity_check_real(df: pd.DataFrame, min_years: float = 2.0) -> None:
    """Fail loudly (with an actionable message) if the parsed table does not look like real OMNI data."""
    msgs = []
    cov = df[SW_COLS + ["dst"]].notna().mean()
    if cov["bz"] < 0.5 or cov["v"] < 0.5:
        msgs.append(f"Bz/V coverage only {cov['bz']:.0%}/{cov['v']:.0%}")
    d = df["dst"].dropna()
    if len(d) < 1000 or not (3 < d.std() < 120):
        msgs.append(f"Dst looks wrong (n={len(d)}, std={d.std():.1f})")
    if df["bz"].dropna().abs().max() > 150 or df["v"].dropna().min() < 150:
        msgs.append("solar-wind values outside physical range")
    if (df.index[-1] - df.index[0]) < pd.Timedelta(days=365 * min_years):
        msgs.append("date range shorter than 2 years")
    # typical solar-wind medians: a wrong column mapping shows up here even if the values are in range
    typical = {"bt": (1.0, 20.0), "v": (250.0, 800.0), "n": (0.5, 30.0), "t": (1e4, 6e5), "bz": (-3.0, 3.0)}
    for c, (lo, hi) in typical.items():
        med = df[c].median()
        if not (lo <= med <= hi):
            msgs.append(f"median {c}={med:.3g} outside the usual {lo:g}..{hi:g} (column map wrong?)")
    allc = df[SW_COLS].notna().all(axis=1).mean()
    if allc < 0.5:
        msgs.append(f"only {allc:.0%} of hours have every solar-wind channel")
    if msgs:
        raise ValueError("OMNI parse sanity check failed: " + "; ".join(msgs) +
                         ". Check the column map OMNI_COLS in omni.py, or run with source: synthetic.")


def synthetic_hourly(start, end, seed=0) -> pd.DataFrame:
    """Offline stand-in: reuses the 5-minute generator in synthetic.py and averages it to hourly. Not physics-grade."""
    from .synthetic import make_synthetic
    five, dst = make_synthetic({"data": {"start": start, "end": end, "cadence_min": 5}}, seed)
    g = five[["w_bt", "w_bx", "w_by", "w_bz", "w_n", "w_v", "w_t"]].rename(columns=lambda c: c[2:])
    h = g.resample("1h", label="right", closed="right").mean()
    h["dst"] = dst["dst"].reindex(h.index)
    h.index.name = "time"
    return h


def load_hourly(cfg, log=print) -> pd.DataFrame:
    d = cfg["data"]
    if d["source"] == "synthetic":
        log("Using SYNTHETIC data (offline smoke test - metrics are not meaningful).")
        df = synthetic_hourly(d["start"], d["end"], cfg["train"]["seed"])
        return fill_short_gaps(df, d.get("max_gap_hours", 3))
    log("Downloading / loading OMNI2 hourly files ...")
    download_omni(d["raw_dir"], d["start"], d["end"], log)
    df = load_omni_hourly(d["raw_dir"], d["start"], d["end"], d.get("max_gap_hours", 3), log)
    sanity_check_real(df)
    return df
