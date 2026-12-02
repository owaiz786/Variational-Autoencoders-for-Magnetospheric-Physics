"""Model 1 (DSCOVR B -> Wind B) and Model 2 (B history -> proton n, V, T).

Model 2 is trained on *real* Wind B -> Wind proton moments, and at inference is
fed the B that Model 1 produced from DSCOVR. For the training period we use
blocked out-of-fold predictions (cross-fitting) so that the downstream storm
classifier sees realistic, not over-optimistic, estimates.
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd
import torch

from .data import D_COLS, W_B_COLS
from .models import SeqRegressor, fit_regressor, get_device, predict
from .windows import window_ends

M_COLS = ["m_bx", "m_by", "m_bz", "m_bt", "e_n", "e_v", "e_t"]


# ------------------------------------------------------------------ helpers
def b_feats(bx, by, bz, bt) -> np.ndarray:
    dbt = np.diff(bt, prepend=bt[:1])
    return np.column_stack([bx, by, bz, bt, dbt])


def targets(df) -> np.ndarray:
    return np.column_stack([np.log10(df["w_n"]), df["w_v"], np.log10(df["w_t"])])


def split_masks(index: pd.DatetimeIndex, cfg) -> dict[str, np.ndarray]:
    s = cfg["split"]
    tr_end, va_end = pd.Timestamp(s["train_end"]) + pd.Timedelta(days=1), pd.Timestamp(s["val_end"]) + pd.Timedelta(days=1)
    return {"train": np.asarray(index <= tr_end), "val": np.asarray((index > tr_end) & (index <= va_end)),
            "test": np.asarray(index > va_end)}


def make_scalers(df, train) -> dict:
    tr = df[train]
    wb = tr[W_B_COLS]
    f = b_feats(*(tr[c].to_numpy() for c in W_B_COLS))
    y = targets(tr)
    return {"b_mu": wb.mean().to_numpy(), "b_sd": wb.std().to_numpy(),
            "f_mu": np.nanmean(f, 0), "f_sd": np.nanstd(f, 0),
            "y_mu": np.nanmean(y, 0), "y_sd": np.nanstd(y, 0)}


def _f32(a):
    return np.asarray(a, dtype=np.float32)


def norm_dscovr(df, sc):
    return _f32((df[D_COLS].to_numpy() - sc["b_mu"]) / sc["b_sd"])


def norm_feats(bx, by, bz, bt, sc):
    return _f32((b_feats(bx, by, bz, bt) - sc["f_mu"]) / sc["f_sd"])


def norm_targets(df, sc):
    return _f32((targets(df) - sc["y_mu"]) / sc["y_sd"])


# ------------------------------------------------------------------ fit / apply
def fit_chain(df, sc, mask, cfg, device, seed, log=print):
    c1, c2 = cfg["mapper"], cfg["proton"]
    # ---- Model 1
    X1 = norm_dscovr(df, sc)
    Y1 = _f32((df[W_B_COLS[:3]].to_numpy() - sc["b_mu"][:3]) / sc["b_sd"][:3])
    L1, k = c1["window"], c1["lookahead"]
    ends = window_ends(np.isfinite(X1).all(1), L1)
    tgt = ends - k
    t0 = np.clip(tgt, 0, None)
    ok = (tgt >= 0) & mask[ends] & mask[t0] & np.isfinite(Y1[t0]).all(1)
    ends, tgt = ends[ok][:: c1["stride"]], tgt[ok][:: c1["stride"]]
    log(f" Model 1: {len(ends):,} training windows")
    m1 = SeqRegressor(4, 3, c1["hidden"], c1["layers"], c1["rnn"], residual=True)
    fit_regressor(m1, X1, Y1, ends, tgt, L1, epochs=c1["epochs"], batch_size=c1["batch_size"], lr=c1["lr"],
                  device=device, seed=seed, log=log, name="M1 DSCOVR->Wind B")
    # ---- Model 2 (real Wind B -> Wind protons)
    Xw = norm_feats(*(df[c].to_numpy() for c in W_B_COLS), sc)
    Y2 = norm_targets(df, sc)
    L2 = c2["window"]
    e2 = window_ends(np.isfinite(Xw).all(1), L2)
    ok = mask[e2] & np.isfinite(Y2[e2]).all(1)
    e2 = e2[ok][:: c2["stride"]]
    log(f" Model 2: {len(e2):,} training windows")
    m2 = SeqRegressor(5, 3, c2["hidden"], c2["layers"], c2["rnn"])
    fit_regressor(m2, Xw, Y2, e2, e2, L2, epochs=c2["epochs"], batch_size=c2["batch_size"], lr=c2["lr"],
                  device=device, seed=seed + 1, noise=c2["input_noise"], log=log, name="M2 B->protons")
    return m1, m2


def apply_chain(df, m1, m2, sc, cfg, device, lo, hi) -> pd.DataFrame:
    """Run DSCOVR -> mapped B -> proton estimates for rows lo..hi (inclusive positions)."""
    c1, c2 = cfg["mapper"], cfg["proton"]
    L1, k, L2 = c1["window"], c1["lookahead"], c2["window"]
    T = len(df)
    ext_lo = max(0, lo - L2)
    X1 = norm_dscovr(df, sc)
    ends = window_ends(np.isfinite(X1).all(1), L1)
    tgt = ends - k
    sel = (tgt >= ext_lo) & (tgt <= hi)
    ends, tgt = ends[sel], tgt[sel]
    mapped = np.full((T, 3), np.nan)
    if len(ends):
        mapped[tgt] = predict(m1, X1, ends, L1, device) * sc["b_sd"][:3] + sc["b_mu"][:3]
    bt = np.sqrt((mapped ** 2).sum(1))
    out = pd.DataFrame(np.nan, index=df.index[lo:hi + 1], columns=M_COLS)
    out[["m_bx", "m_by", "m_bz"]] = mapped[lo:hi + 1]
    out["m_bt"] = bt[lo:hi + 1]
    Xm = norm_feats(mapped[:, 0], mapped[:, 1], mapped[:, 2], bt, sc)
    e2 = window_ends(np.isfinite(Xm).all(1), L2)
    e2 = e2[(e2 >= lo) & (e2 <= hi)]
    if len(e2):
        y = predict(m2, Xm, e2, L2, device) * sc["y_sd"] + sc["y_mu"]
        est = np.full((T, 3), np.nan)
        est[e2] = np.column_stack([10 ** y[:, 0], y[:, 1], 10 ** y[:, 2]])
        out[["e_n", "e_v", "e_t"]] = est[lo:hi + 1]
    return out


# ------------------------------------------------------------------ evaluation
def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")


def evaluate_mappers(df, feat, masks, sc) -> dict:
    res = {}
    for name in ("val", "test"):
        m = masks[name]
        d, f = df[m], feat[m]
        r = {}
        comp = {}
        for c in ("bx", "by", "bz", "bt"):
            ok = f[f"m_{c}"].notna() & d[f"w_{c}"].notna() & d[f"d_{c}"].notna()
            a, w, raw = f.loc[ok, f"m_{c}"].to_numpy(), d.loc[ok, f"w_{c}"].to_numpy(), d.loc[ok, f"d_{c}"].to_numpy()
            comp[c] = {"n": int(ok.sum()), "rmse_mapped": _rmse(a, w), "rmse_raw_dscovr": _rmse(raw, w),
                       "corr_mapped": _corr(a, w), "corr_raw_dscovr": _corr(raw, w)}
        r["mapper_B"] = comp
        prot = {}
        tr = {"n": (lambda s: np.log10(s), "e_n", "w_n", "log10 n"),
              "v": (lambda s: s, "e_v", "w_v", "V km/s"),
              "t": (lambda s: np.log10(s), "e_t", "w_t", "log10 T")}
        for key, (fn, ec, wc, label) in tr.items():
            ok = f[ec].notna() & d[wc].notna()
            est, tru = fn(f.loc[ok, ec].to_numpy()), fn(d.loc[ok, wc].to_numpy())
            mu = {"n": sc["y_mu"][0], "v": sc["y_mu"][1], "t": sc["y_mu"][2]}[key]
            ss_res, ss_tot = np.sum((tru - est) ** 2), np.sum((tru - tru.mean()) ** 2)
            prot[label] = {"n": int(ok.sum()), "rmse": _rmse(est, tru), "rmse_train_mean_baseline": _rmse(np.full_like(tru, mu), tru),
                           "r2": float(1 - ss_res / ss_tot), "corr": _corr(est, tru)}
        r["proton_estimates"] = prot
        res[name] = r
    return res


# ------------------------------------------------------------------ driver
def train_mappers(cfg, log=print):
    d, out = cfg["data"], cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(d["processed_dir"] / "merged_5min.parquet")
    masks = split_masks(df.index, cfg)
    sc = make_scalers(df, masks["train"])
    device = get_device(cfg["train"]["device"])
    seed = cfg["train"]["seed"]
    log(f"device: {device}; rows train/val/test = {masks['train'].sum():,}/{masks['val'].sum():,}/{masks['test'].sum():,}")
    feat = pd.DataFrame(np.nan, index=df.index, columns=M_COLS)

    K, emb = cfg["storm"]["cross_fit_folds"], cfg["storm"]["embargo_steps"]
    pos = np.flatnonzero(masks["train"])
    if K and K > 1:
        for i, blk in enumerate(np.array_split(pos, K)):
            lo, hi = int(blk[0]), int(blk[-1])
            fit_mask = masks["train"].copy()
            fit_mask[max(0, lo - emb): hi + emb + 1] = False
            log(f"Cross-fit fold {i + 1}/{K}: holding out rows {lo:,}-{hi:,}")
            m1, m2 = fit_chain(df, sc, fit_mask, cfg, device, seed + 10 * (i + 1), log)
            feat.iloc[lo:hi + 1] = apply_chain(df, m1, m2, sc, cfg, device, lo, hi).to_numpy()
    log("Fitting final models on the full training period")
    m1, m2 = fit_chain(df, sc, masks["train"], cfg, device, seed, log)
    first_eval = int(np.flatnonzero(~masks["train"])[0])
    feat.iloc[first_eval:] = apply_chain(df, m1, m2, sc, cfg, device, first_eval, len(df) - 1).to_numpy()
    if not (K and K > 1):
        feat.iloc[: first_eval] = apply_chain(df, m1, m2, sc, cfg, device, 0, first_eval - 1).to_numpy()
        log("WARNING: cross_fit_folds=0 -> training-period features are in-sample (optimistic).")

    keep = df[["w_n", "w_v", "w_t", "w_bz", "w_bt"]]
    pd.concat([feat, keep], axis=1).to_parquet(out / "features_5min.parquet")
    torch.save({"m1": m1.state_dict(), "m2": m2.state_dict(), "scalers": {k: v.tolist() for k, v in sc.items()},
                "cfg_mapper": cfg["mapper"], "cfg_proton": cfg["proton"]}, out / "mappers.pt")
    metrics = evaluate_mappers(df, feat, masks, sc)
    (out / "mapper_metrics.json").write_text(json.dumps(metrics, indent=2))
    for s in ("val", "test"):
        v = metrics[s]["proton_estimates"]
        log(f"[{s}] proton R2: " + ", ".join(f"{k}={x['r2']:.2f}" for k, x in v.items()))
    return metrics
