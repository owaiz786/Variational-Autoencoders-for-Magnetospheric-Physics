"""Read the raw archives and build the aligned 5-minute table + hourly Dst table.

All timestamps in the processed tables are *interval-end* stamps (the value at
12:05 summarises 12:00-12:05; the Dst at 13:00 is the Dst of the hour 12:00-13:00).
This makes it easy to guarantee that nothing from the future leaks into a feature.
"""
from __future__ import annotations
import concurrent.futures as cf
from pathlib import Path

import cdflib
import numpy as np
import pandas as pd
from tqdm import tqdm

D_COLS = ["d_bx", "d_by", "d_bz", "d_bt"]
W_B_COLS = ["w_bx", "w_by", "w_bz", "w_bt"]
W_P_COLS = ["w_n", "w_v", "w_t"]
K_PER_KMS2 = 60.57  # T[K] = m_p * w^2 / (2 k_B) with w in km/s


def _resample(df: pd.DataFrame, cadence_min: int, min_frac: float = 0.4) -> pd.DataFrame:
    """Mean-resample to interval-END stamps; bins with < min_frac of the typical sample count become NaN."""
    r = df.resample(f"{cadence_min}min", label="right", closed="right")
    out = r.mean()
    cnt = r.count().max(axis=1)
    typical = cnt[cnt > 0].median()
    if pd.notna(typical):
        out[cnt < min_frac * typical] = np.nan
    return out


# ----------------------------------------------------------------------------- DSCOVR
# Source: NASA SPDF/CDAWeb DSCOVR_H0_MAG (1-second definitive magnetometer data, one CDF per day, ~7 MB).
# Each daily file is reduced to the target cadence right after download and the big CDF is deleted.
def dscovr_dir_for(raw_dir, frame, cadence) -> Path:
    return Path(raw_dir) / f"dscovr_{frame}_{cadence}min"


def dscovr_dir(cfg) -> Path:
    d = cfg["data"]
    return dscovr_dir_for(d["raw_dir"], d["frame"], d["cadence_min"])


def dscovr_frame(idx, b, frame, cadence) -> pd.DataFrame:
    b = _clean(np.asarray(b, dtype="float64"))
    b[np.abs(b) > 500] = np.nan
    df = pd.DataFrame({"d_bx": b[:, 0], "d_by": b[:, 1], "d_bz": b[:, 2]}, index=idx)
    df["d_bt"] = np.sqrt((df[["d_bx", "d_by", "d_bz"]] ** 2).sum(axis=1, skipna=False))
    return _resample(df, cadence)


def reduce_dscovr_cdf(path, out_path, frame: str, cadence: int) -> None:
    cdf = cdflib.CDF(str(path))
    idx = _epoch(cdf)
    wanted = "B1" + frame.upper()
    _, b = _pick(cdf, [wanted], path)
    df = dscovr_frame(idx, b, frame, cadence)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)


def load_dscovr(cfg) -> pd.DataFrame:
    files = sorted(dscovr_dir(cfg).glob("*.parquet"))
    if not files:
        raise FileNotFoundError("No reduced DSCOVR files found - run `python -m solarstorm download` first.")
    parts = [pd.read_parquet(f) for f in tqdm(files, desc="read DSCOVR")]
    out = pd.concat(parts).sort_index()
    # collapse duplicate interval-end stamps coming from overlapping daily files
    out = out.groupby(level=0, sort=True).mean()
    out.index.name = "time"
    return out


# ----------------------------------------------------------------------------- Wind
def _epoch(cdf) -> pd.DatetimeIndex:
    for name in ("Epoch1", "Epoch", "EPOCH", "Epoch3"):
        try:
            ep = cdf.varget(name)
            return pd.to_datetime(np.asarray(cdflib.cdfepoch.to_datetime(ep)))
        except Exception:
            continue
    raise KeyError("no Epoch variable in CDF")


def _pick(cdf, names, path):
    info = cdf.cdf_info()
    have = list(info.zVariables) + list(info.rVariables)
    for n in names:
        if n in have:
            return n, np.asarray(cdf.varget(n), dtype="float64")
    raise KeyError(f"{path}: none of {names} found. Variables in file: {have}")


def _clean(a):
    a = a.copy()
    a[np.abs(a) > 1e20] = np.nan
    return a


def _read_wind_mfi(args) -> pd.DataFrame:
    """Read one Wind MFI CDF file and return a 5-min resampled frame of B (GSE or GSM).

    Wind MFI CDFs do *not* contain a single 'BGSE'/'BGSM' vector variable.
    Instead they provide cartesian components as 'BGSEc' / 'BGSMc' (3 x N),
    and magnitude+angles as 'BGSEa' / 'BGSMa'. We therefore read 'BGSEc'/'BGSMc'
    and transpose to (N, 3).
    """
    path, frame, cadence = args
    cdf = cdflib.CDF(str(path))
    idx = _epoch(cdf)

    suffix = "GSE" if frame == "gse" else "GSM"
    candidates = [f"B{suffix}c", f"B{suffix}", f"B{suffix}a"]

    info = cdf.cdf_info()
    have = list(info.zVariables) + list(info.rVariables)
    name = next((c for c in candidates if c in have), None)
    if name is None:
        raise KeyError(f"{path}: none of {candidates} found. Variables in file: {have}")

    b = np.asarray(cdf.varget(name), dtype="float64")

    # Wind MFI stores components as (3, N) -> transpose to (N, 3)
    if b.ndim == 2 and b.shape[0] == 3 and b.shape[1] != 3:
        b = b.T
    elif b.ndim == 2 and b.shape[1] == 3:
        pass  # already (N, 3)
    else:
        raise ValueError(f"{path}: variable {name} has unsupported shape {b.shape}")

    b = _clean(b)
    b[np.abs(b) > 500] = np.nan
    df = pd.DataFrame({"w_bx": b[:, 0], "w_by": b[:, 1], "w_bz": b[:, 2]}, index=idx)
    df["w_bt"] = np.sqrt((df[["w_bx", "w_by", "w_bz"]] ** 2).sum(axis=1, skipna=False))
    return _resample(df, cadence)


def _read_wind_swe(args) -> pd.DataFrame:
    path, _, cadence = args
    cdf = cdflib.CDF(str(path))
    idx = _epoch(cdf)
    _, n = _pick(cdf, ["Proton_Np_nonlin", "Np", "Proton_Np_moment"], path)
    _, v = _pick(cdf, ["Proton_V_nonlin", "V_GSE", "Proton_V_moment"], path)
    _, w = _pick(cdf, ["Proton_W_nonlin", "THERMAL_SPD", "Proton_W_moment"], path)
    n, v, w = _clean(n), _clean(v), _clean(w)
    if v.ndim == 2:
        v = np.sqrt((v ** 2).sum(axis=1))
    n[(n <= 0) | (n > 500)] = np.nan
    v[(v < 100) | (v > 4000)] = np.nan
    w[(w <= 0) | (w > 1000)] = np.nan
    df = pd.DataFrame({"w_n": n, "w_v": v, "w_t": K_PER_KMS2 * w ** 2}, index=idx)
    return _resample(df, cadence)


def _load_wind(folder: Path, fn, cfg) -> pd.DataFrame:
    d = cfg["data"]
    files = sorted(folder.glob("*.cdf"))
    if not files:
        raise FileNotFoundError(f"No CDF files in {folder} - run `python -m solarstorm download` first.")
    args = [(str(f), d["frame"], d["cadence_min"]) for f in files]
    with cf.ProcessPoolExecutor(d["workers"]) as ex:
        parts = list(tqdm(ex.map(fn, args, chunksize=4), total=len(args), desc=f"read {folder.name}"))
    out = pd.concat(parts).sort_index()
    # collapse duplicate interval-end stamps coming from overlapping daily files
    out = out.groupby(level=0, sort=True).mean()
    out.index.name = "time"
    return out


# ----------------------------------------------------------------------------- OMNI / Dst
def load_dst(cfg) -> pd.DataFrame:
    """Hourly Dst (nT), indexed by hour END time. OMNI2 word 41 = Dst, fill 99999."""
    d = cfg["data"]
    frames = []
    for f in sorted((d["raw_dir"] / "omni").glob("omni2_*.dat")):
        a = pd.read_csv(f, sep=r"\s+", header=None, usecols=[0, 1, 2, 40], names=["year", "doy", "hour", "dst"])
        start = pd.to_datetime(a["year"].astype(str), format="%Y") + pd.to_timedelta(a["doy"] - 1, unit="D") \
            + pd.to_timedelta(a["hour"], unit="h")
        frames.append(pd.DataFrame({"dst": a["dst"].where(a["dst"] < 9999).to_numpy()}, index=start + pd.Timedelta(hours=1)))
    if not frames:
        raise FileNotFoundError("No OMNI files found - run `python -m solarstorm download` first.")
    out = pd.concat(frames).sort_index()
    # guard against duplicate stamps if a file was downloaded twice
    out = out.groupby(level=0, sort=True).mean()
    out.index.name = "time"
    return out


# ----------------------------------------------------------------------------- prepare
def prepare(cfg):
    d = cfg["data"]
    out = d["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    dsc = load_dscovr(cfg)
    wmag = _load_wind(d["raw_dir"] / "wind_mfi", _read_wind_mfi, cfg)
    wpla = _load_wind(d["raw_dir"] / "wind_swe", _read_wind_swe, cfg)
    full = pd.date_range(pd.Timestamp(d["start"]) + pd.Timedelta(minutes=d["cadence_min"]),
                         pd.Timestamp(d["end"]) + pd.Timedelta(days=1), freq=f"{d['cadence_min']}min")
    df = pd.concat([dsc, wmag, wpla], axis=1).reindex(full)
    df = df.interpolate(limit=d["max_gap_steps"], limit_area="inside")
    df.index.name = "time"
    df.to_parquet(out / "merged_5min.parquet")
    dst = load_dst(cfg)
    dst = dst[(dst.index > full[0]) & (dst.index <= full[-1])]
    dst.to_parquet(out / "dst_hourly.parquet")
    cov = df.notna().mean().round(3).to_dict()
    print("Saved", out / "merged_5min.parquet", "rows:", len(df))
    print("Coverage per column:", cov)