"""Download DSCOVR, Wind and OMNI (Dst) data from NOAA / NASA public archives.

Sources
  DSCOVR magnetometer (1-s CDF)       : https://spdf.gsfc.nasa.gov/pub/data/dscovr/h0/mag/YYYY/
  Wind MFI key parameters (CDF)       : https://spdf.gsfc.nasa.gov/pub/data/wind/mfi/mfi_k0/YYYY/
  Wind SWE key parameters (CDF)       : https://spdf.gsfc.nasa.gov/pub/data/wind/swe/swe_k0/YYYY/
  OMNI2 hourly (contains Dst)         : https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/
Files are cached; re-running only fetches what is missing.
"""
from __future__ import annotations
import re
import concurrent.futures as cf
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry
from tqdm import tqdm

DSCOVR_MAG = "https://spdf.gsfc.nasa.gov/pub/data/dscovr/h0/mag"
WIND_MFI = "https://spdf.gsfc.nasa.gov/pub/data/wind/mfi/mfi_k0"
WIND_SWE = "https://spdf.gsfc.nasa.gov/pub/data/wind/swe/swe_k0"
OMNI = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"

_session = None


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(total=5, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=32))
        s.headers["User-Agent"] = "solarstorm-research/0.1"
        _session = s
    return _session


def list_dir(url: str) -> list[str]:
    r = session().get(url, timeout=60)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    names = re.findall(r"""href=["']([^"'?#]+)["']""", r.text)
    return [n.rstrip("/").split("/")[-1] for n in names if not n.endswith("/")]


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session().get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    return dest


def _months(start, end):
    return pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")


def _in_range(day: str, start, end) -> bool:
    d = pd.Timestamp(day)
    return pd.Timestamp(start) <= d <= pd.Timestamp(end)


def plan_dscovr(start, end) -> list[tuple[str, str]]:
    return plan_wind(DSCOVR_MAG, "dscovr_h0_mag", start, end)


def plan_wind(root, prefix, start, end) -> list[tuple[str, str]]:
    pat = re.compile(rf"^{prefix}_(\d{{8}})_v(\d+)\.cdf$")
    out = []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        url = f"{root}/{year}/"
        best = {}
        for name in list_dir(url):
            m = pat.match(name)
            if m and _in_range(m.group(1), start, end):
                if m.group(1) not in best or int(m.group(2)) > best[m.group(1)][0]:
                    best[m.group(1)] = (int(m.group(2)), name)
        out += [(url + n, n) for _, n in best.values()]
    return out


def _download_many(items, folder: Path, workers: int, desc: str):
    if not items:
        raise RuntimeError(f"{desc}: the server listing returned no files for this date range. "
                           "Check your internet connection and the URL patterns at the top of download.py.")
    folder.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, url, folder / name) for url, name in items]
        for f in tqdm(cf.as_completed(futs), total=len(futs), desc=desc):
            f.result()


def _dscovr_job(url, name, raw: Path, frame: str, cadence: int):
    from .data import dscovr_dir_for, reduce_dscovr_cdf
    out = dscovr_dir_for(raw, frame, cadence) / name.replace(".cdf", ".parquet")
    if out.exists():
        return None
    tmp = fetch(url, raw / "_tmp" / name)
    try:
        reduce_dscovr_cdf(tmp, out, frame, cadence)
    except Exception as e:                       # one corrupt day must not kill a 9-year download
        return f"{name}: {e}"
    finally:
        tmp.unlink(missing_ok=True)
    return None


def download_dscovr(cfg):
    d = cfg["data"]
    items = plan_dscovr(d["start"], d["end"])
    if not items:
        raise RuntimeError("DSCOVR listing at spdf.gsfc.nasa.gov returned no files - check connectivity.")
    print(f"{len(items)} DSCOVR daily files to fetch and reduce to {d['cadence_min']}-min ({d['frame']}).")
    errors = []
    with cf.ThreadPoolExecutor(d["workers"]) as ex:
        futs = [ex.submit(_dscovr_job, u, n, d["raw_dir"], d["frame"], d["cadence_min"]) for u, n in items]
        for f in tqdm(cf.as_completed(futs), total=len(futs), desc="DSCOVR mag"):
            r = f.result()
            if r:
                errors.append(r)
    if errors:
        print(f"WARNING: {len(errors)} DSCOVR files failed (first 3): {errors[:3]}")
        if len(errors) > 0.1 * len(items):
            raise RuntimeError("More than 10% of DSCOVR files failed - see messages above.")


def download_all(cfg):
    d, raw = cfg["data"], cfg["data"]["raw_dir"]
    w = d["workers"]
    print("Listing + downloading DSCOVR magnetometer files ...")
    download_dscovr(cfg)
    print("Listing Wind MFI files ...")
    _download_many(plan_wind(WIND_MFI, "wi_k0_mfi", d["start"], d["end"]), raw / "wind_mfi", w, "Wind MFI")
    print("Listing Wind SWE files ...")
    _download_many(plan_wind(WIND_SWE, "wi_k0_swe", d["start"], d["end"]), raw / "wind_swe", w, "Wind SWE")
    years = range(pd.Timestamp(d["start"]).year, pd.Timestamp(d["end"]).year + 1)
    omni = [(OMNI.format(year=y), f"omni2_{y}.dat") for y in years]
    _download_many(omni, raw / "omni", w, "OMNI/Dst")
