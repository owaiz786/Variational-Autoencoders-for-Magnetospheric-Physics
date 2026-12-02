"""Writes fake omni2_YYYY.dat files in the real 55-column layout (fill values, glued rows, gaps, outliers)."""
import numpy as np
import pandas as pd
from solarstorm.omni import synthetic_hourly


def write_fake_omni(raw_dir, start, end, seed=0, gap_frac=0.02, glue_every=997, outliers=True):
    h = synthetic_hourly(start, end, seed)
    rng = np.random.default_rng(seed)
    n = len(h)
    h = h.copy()
    # long data gaps (days) + scattered single-hour holes
    for s in rng.integers(0, n - 200, 6):
        h.iloc[s:s + int(rng.integers(24, 200))] = np.nan
    h[rng.random(n) < gap_frac] = np.nan
    if outliers:
        h.iloc[rng.integers(0, n, 20), h.columns.get_loc("bz")] = 5000.0       # unphysical spikes
    start_times = h.index - pd.Timedelta(hours=1)                              # file stamps are hour START
    raw_dir.mkdir(parents=True, exist_ok=True)
    for y, g in h.groupby(start_times.year):
        lines = []
        for t0, (_, r) in zip(start_times[start_times.year == y], g.iterrows()):
            tok = ["0"] * 55
            tok[0], tok[1], tok[2] = str(t0.year), str(t0.dayofyear), str(t0.hour)
            f = lambda v, fill, fmt: fill if not np.isfinite(v) else fmt % v
            tok[8] = f(r["bt"], "999.9", "%.1f"); tok[9] = tok[8]; tok[12] = f(r["bx"], "999.9", "%.1f")
            tok[13] = f(r["by"], "999.9", "%.1f"); tok[14] = f(r["bz"], "999.9", "%.1f")
            tok[15] = tok[13]; tok[16] = tok[14]
            tok[22] = f(r["t"], "9999999", "%d") if np.isfinite(r["t"]) else "9999999"
            tok[23] = f(r["n"], "999.9", "%.1f"); tok[24] = f(r["v"], "9999.", "%.0f")
            tok[38] = "13"; tok[40] = "99999" if not np.isfinite(r["dst"]) else "%d" % round(r["dst"])
            line = " ".join(tok)
            lines.append(line)
        if glue_every:
            for i in range(0, len(lines), glue_every):
                lines[i] = lines[i].replace(" ", "", 1)      # glue first two tokens -> wrong token count -> must be skipped
        (raw_dir / f"omni2_{y}.dat").write_text("\n".join(lines) + "\n")
    return h
