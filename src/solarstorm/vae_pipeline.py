"""Uncertainty-aware anomaly detection + geomagnetic-storm forecasting from solar-wind time series.

    hourly L1 solar wind (OMNI2: ACE/Wind/DSCOVR)
        |  sequence VAE trained ONLY on quiet (non-storm) windows
        v
    per-window anomaly scores (reconstruction error, KL to the quiet prior) + latent vector mu
        |  concatenated with the raw solar-wind features of each hour
        v
    GRU classifier  ->  P(Dst <= threshold at some hour in the next H hours)

Compared on identical rows and an identical chronological split against
    raw_gru          GRU on raw features only
    ae_gru           plain (non-variational) autoencoder features + raw features
    vae_gru_scores   ablation: VAE scores only (no latent vector) + raw features
    vae_score_logreg VAE anomaly scores alone, logistic regression
    threshold_rule   rule on the coupling electric field Ey = -V*Bz (max of last 3 h), Platt-calibrated
"""
from __future__ import annotations
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .omni import load_hourly
from .vae import (GRUClassifier, SeqVAE, assert_finite, decode_latent, get_device, predict_proba, reconstruct,
                  set_seed, train_autoencoder, train_classifier, window_features)
from .windows import gather, window_ends

CHANNELS = ["bt", "bx", "by", "bz", "log_n", "v", "log_t", "ey", "log_pdyn"]
CLIP = 10.0
GRU_MODELS = ["raw_gru", "ae_gru", "vae_gru", "vae_gru_scores"]
SCALAR_MODELS = ["vae_score_logreg", "threshold_rule"]
ALL_MODELS = GRU_MODELS + SCALAR_MODELS

DEFAULTS = {
    "data": {"source": "omni", "start": "2000-01-01", "end": "2024-12-31", "raw_dir": "data/raw/omni", "max_gap_hours": 3},
    "split": {"train_end": "2014-12-31", "val_end": "2018-12-31"},
    "vae": {"window": 24, "hidden": 64, "latent_dim": 8, "beta": 1.0, "kl_anneal_epochs": 4, "epochs": 25,
            "batch_size": 256, "lr": 0.002, "stride": 2, "quiet_dst": -30, "patience": 6},
    "clf": {"seq_len": 12, "hidden": 64, "layers": 1, "dropout": 0.2, "epochs": 15, "batch_size": 512, "lr": 0.002,
            "patience": 4, "n_seeds": 3, "pos_weight": 1.0},
    "storm": {"dst_threshold": -50, "extreme_threshold": -200, "horizon_hours": 6, "onset_only": True,
              "threshold_policy": "fbeta", "fbeta": 2.0, "max_pofd": 0.02},
    "robustness": {"noise_levels": [0.0, 0.1, 0.25, 0.5], "dropout_rates": [0.0, 0.1, 0.3]},
    "plots": {"tsne_points": 3000},
    "train": {"seed": 42, "device": "auto"},
    "output_dir": "outputs_vae",
}


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_vae_config(path) -> dict:
    with open(path) as f:
        cfg = _merge(DEFAULTS, yaml.safe_load(f) or {})
    cfg["data"]["raw_dir"] = Path(cfg["data"]["raw_dir"])
    cfg["output_dir"] = Path(cfg["output_dir"])
    return cfg


# ----------------------------------------------------------------------------- features / labels
def build_channels(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    for c in ("bt", "bx", "by", "bz", "v"):
        f[c] = df[c]
    f["log_n"] = np.log10(df["n"].clip(lower=0.05))
    f["log_t"] = np.log10(df["t"].clip(lower=1e3))
    f["ey"] = -df["v"] * df["bz"] * 1e-3                                   # mV/m, positive for southward Bz
    f["log_pdyn"] = np.log10(1.6726e-6 * df["n"].clip(lower=0.05) * df["v"] ** 2)
    return f[CHANNELS]


def split_masks(index: pd.DatetimeIndex, cfg) -> dict:
    s = cfg["split"]
    tr = pd.Timestamp(s["train_end"]) + pd.Timedelta(days=1)
    va = pd.Timestamp(s["val_end"]) + pd.Timedelta(days=1)
    return {"train": np.asarray(index <= tr), "val": np.asarray((index > tr) & (index <= va)), "test": np.asarray(index > va)}


def make_labels(dst: pd.Series, H: int, thr: float, onset_only: bool):
    r = dst.iloc[::-1].rolling(H, min_periods=H).min().iloc[::-1]          # min Dst over t .. t+H-1
    fut_min = r.shift(-1)                                                  # min Dst over t+1 .. t+H
    y = (fut_min <= thr).astype(int)
    valid = fut_min.notna() & dst.notna()
    if onset_only:
        valid &= dst > thr
    return y, valid, fut_min


def quiet_mask(dst: np.ndarray, q: float, L: int, H: int) -> np.ndarray:
    """True at t if Dst > q for every hour in [t-L+1, t+H] (a window that is *really* quiet; NaN Dst counts as not quiet)."""
    T = len(dst)
    bad = ~(dst > q)
    cs = np.concatenate([[0], np.cumsum(bad)])
    t = np.arange(T)
    lo, hi = t - L + 1, t + H
    ok = (lo >= 0) & (hi < T)
    out = np.zeros(T, bool)
    out[ok] = (cs[hi[ok] + 1] - cs[lo[ok]]) == 0
    return out


def fit_scaler(F: pd.DataFrame, train_mask: np.ndarray):
    tr = F[train_mask]
    mu = np.nanmean(tr.to_numpy(), axis=0)
    sd = np.nanstd(tr.to_numpy(), axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return mu, sd


def normalise(F: pd.DataFrame, mu, sd) -> np.ndarray:
    return np.clip((F.to_numpy(dtype="float64") - mu) / sd, -CLIP, CLIP).astype("float32")     # NaN stays NaN (missing)


# ----------------------------------------------------------------------------- featurizer (VAE / AE -> per-hour matrices)
class Featurizer:
    """Turns a (T, F) normalised series (NaN = missing) into the per-hour matrices every model consumes."""

    def __init__(self, vae, ae, L, S, device, ey_idx):
        self.vae, self.ae, self.L, self.S, self.device, self.ey_idx = vae, ae, L, S, device, ey_idx
        self.vf_mu = self.vf_sd = self.af_mu = self.af_sd = None

    def raw(self, Xn):
        T, zd = len(Xn), self.vae.zdim
        valid_x = np.isfinite(Xn).all(axis=1)
        Xf = np.nan_to_num(Xn, nan=0.0)
        vends = window_ends(valid_x, self.L)
        mse, kl, mu = window_features(self.vae, Xf, vends, self.device)
        amse, _, z = window_features(self.ae, Xf, vends, self.device)
        VF = np.full((T, 2 + zd), np.nan, "float32")
        AF = np.full((T, 1 + zd), np.nan, "float32")
        VF[vends] = np.column_stack([np.log10(mse + 1e-4), np.log10(kl + 1e-3), mu])
        AF[vends] = np.column_stack([np.log10(amse + 1e-4), z])
        vf_valid = np.zeros(T, bool); vf_valid[vends] = True
        return {"Xf": Xf, "VF": VF, "AF": AF, "vf_valid": vf_valid, "mse": _scatter(T, vends, mse), "kl": _scatter(T, vends, kl),
                "mu": _scatter2(T, vends, mu), "vends": vends}

    def fit(self, raw, train_mask):
        m = raw["vf_valid"] & train_mask
        if m.sum() < 10:
            raise RuntimeError("Fewer than 10 valid training hours for VAE features - widen the date range.")
        self.vf_mu, self.vf_sd = _stats(raw["VF"][m]); self.af_mu, self.af_sd = _stats(raw["AF"][m])

    def assemble(self, raw):
        Xf, ok = raw["Xf"], raw["vf_valid"]
        VFn = np.nan_to_num(np.clip((raw["VF"] - self.vf_mu) / self.vf_sd, -CLIP, CLIP), nan=0.0).astype("float32")
        AFn = np.nan_to_num(np.clip((raw["AF"] - self.af_mu) / self.af_sd, -CLIP, CLIP), nan=0.0).astype("float32")
        ey = pd.Series(Xf[:, self.ey_idx])
        ey3 = ey.rolling(3, min_periods=1).max().to_numpy(dtype="float32")[:, None]
        mats = {"raw_gru": Xf, "ae_gru": np.hstack([Xf, AFn]), "vae_gru": np.hstack([Xf, VFn]),
                "vae_gru_scores": np.hstack([Xf, VFn[:, :2]])}
        scal = {"vae_score_logreg": VFn[:, :2], "threshold_rule": ey3}
        cends = window_ends(ok, self.S)
        for k, m in {**mats, **scal}.items():
            assert_finite(f"features[{k}]", m)
        return {"mats": mats, "scalars": scal, "cends": cends}


def _stats(a):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0)
    return np.where(np.isfinite(mu), mu, 0.0), np.where(np.isfinite(sd) & (sd > 1e-3), sd, 1.0)


def _scatter(T, idx, v):
    o = np.full(T, np.nan, "float32"); o[idx] = v; return o


def _scatter2(T, idx, v):
    o = np.full((T, v.shape[1]), np.nan, "float32"); o[idx] = v; return o


# ----------------------------------------------------------------------------- metrics
def _div(a, b):
    return float(a / b) if b else None


def ece_score(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def select_threshold(y, p, policy, beta, max_pofd):
    if len(y) == 0 or y.sum() == 0 or np.ptp(p) == 0:
        return 0.5
    best, best_s = 0.5, -1.0
    for th in np.unique(np.quantile(p, np.linspace(0.5, 0.9995, 400))):
        pred = p >= th
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        fn, tn = np.sum(~pred & (y == 1)), np.sum(~pred & (y == 0))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        pofd = fp / (fp + tn) if fp + tn else 0.0
        b = 1.0 if policy == "max_f1" else beta
        if policy == "pofd":
            s = rec if pofd <= max_pofd else -1.0
        else:
            s = (1 + b * b) * prec * rec / (b * b * prec + rec) if prec + rec else 0.0
        if s > best_s:
            best, best_s = float(th), s
    return best


def binary_metrics(y, p, th) -> dict:
    """Undefined quantities (empty denominators) are reported as None, never NaN."""
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype="float64")
    pred = p >= th
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    rec, pofd = _div(tp, tp + fn), _div(fp, fp + tn)
    out = {"threshold": float(th), "n": int(len(y)), "n_pos": int(y.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "precision": _div(tp, tp + fp), "recall": rec, "false_alarm_rate_pofd": pofd, "false_alarm_ratio": _div(fp, tp + fp),
           "tss": (rec - pofd) if rec is not None and pofd is not None else None,
           "brier": float(np.mean((p - y) ** 2)) if len(y) else None, "ece": ece_score(y, p) if len(y) else None,
           "roc_auc": None, "pr_auc": None}
    if 0 < y.sum() < len(y):
        out["roc_auc"], out["pr_auc"] = float(roc_auc_score(y, p)), float(average_precision_score(y, p))
    return out


def storm_onsets(dst: pd.Series, thr: float, quiet_hours: int = 12) -> pd.DatetimeIndex:
    quiet = (dst > thr).astype(int).rolling(quiet_hours).sum().shift(1) == quiet_hours
    return dst.index[(dst <= thr) & quiet]


def event_table(onsets, dst, probs: pd.DataFrame, thresholds: dict, H: int, ext_thr: float) -> pd.DataFrame:
    rows = []
    for t in onsets:
        win = probs.loc[t - pd.Timedelta(hours=H): t - pd.Timedelta(hours=1)]
        r = {"onset": t, "min_dst_72h": float(dst.loc[t: t + pd.Timedelta(hours=72)].min())}
        r["extreme"] = r["min_dst_72h"] <= ext_thr
        for name, th in thresholds.items():
            w = win[name].dropna() if name in win else pd.Series(dtype=float)
            if w.empty:
                r[f"{name}_hit"], r[f"{name}_max_prob"], r[f"{name}_lead_h"] = None, np.nan, np.nan
                continue
            fired = w[w >= th]
            r[f"{name}_hit"] = bool(len(fired))
            r[f"{name}_max_prob"] = float(w.max())
            r[f"{name}_lead_h"] = float((t - fired.index[0]) / pd.Timedelta(hours=1)) if len(fired) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_events(ev: pd.DataFrame, names) -> dict:
    out = {}
    for label, sub in (("all_storms", ev), ("extreme_storms", ev[ev["extreme"]] if len(ev) else ev)):
        res = {"n_events": int(len(sub))}
        for n in names:
            if len(sub) == 0 or f"{n}_hit" not in sub:
                res[n] = {"n_scored": 0, "n_hit": 0, "event_recall": None, "median_lead_h": None}
                continue
            h = sub[f"{n}_hit"].dropna()
            lead = sub[f"{n}_lead_h"].dropna()
            res[n] = {"n_scored": int(len(h)), "n_hit": int(h.sum()), "event_recall": float(h.mean()) if len(h) else None,
                      "median_lead_h": float(lead.median()) if len(lead) else None}
        out[label] = res
    return out


def _json_clean(o):
    if isinstance(o, dict):
        return {str(k): _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return o


# ----------------------------------------------------------------------------- robustness
def corrupt(Xn, finite, rng, noise=0.0, drop=0.0, max_gap=3):
    """Gaussian noise on every observed value and/or random whole-hour dropouts repaired by short-gap interpolation.
    Observed/missing pattern of the clean data is preserved so the evaluated rows stay identical."""
    Xc = Xn.copy()
    if noise > 0:
        Xc[finite] = Xc[finite] + noise * rng.standard_normal(int(finite.sum())).astype("float32")
    if drop > 0:
        rows = np.where(finite.all(axis=1))[0]
        sel = rows[rng.random(len(rows)) < drop]
        Xc[sel] = np.nan
        Xc = np.array(pd.DataFrame(Xc).interpolate(limit=max_gap, limit_area="inside").to_numpy(), dtype="float32")   # writable copy
        Xc[finite & ~np.isfinite(Xc)] = 0.0          # un-repairable hole: fall back to the training mean (0 in z-units)
    Xc[~finite] = np.nan
    return np.clip(Xc, -CLIP, CLIP).astype("float32")


# ----------------------------------------------------------------------------- driver
def run_vae(cfg, log=print):
    out = cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["train"]["seed"]
    set_seed(seed)
    device = get_device(cfg["train"]["device"])
    vc, cc, sc = cfg["vae"], cfg["clf"], cfg["storm"]
    L, S, H = vc["window"], cc["seq_len"], sc["horizon_hours"]
    log(f"device: {device}")

    # ---- 1. data -----------------------------------------------------------------------------------
    df = load_hourly(cfg, log)
    idx = df.index
    chan = build_channels(df)
    masks = split_masks(idx, cfg)
    if masks["train"].sum() < 1000 or masks["test"].sum() < 100:
        raise RuntimeError("Train/test split is too small - adjust data.start/end and split.* in the config.")
    mu_s, sd_s = fit_scaler(chan, masks["train"])
    Xn = normalise(chan, mu_s, sd_s)
    finite = np.isfinite(Xn)
    dst = df["dst"]
    y_s, lab_valid_s, fut_min = make_labels(dst, H, sc["dst_threshold"], sc["onset_only"])
    y_all, lab_valid = y_s.to_numpy(), lab_valid_s.to_numpy()
    nan_report = {"hours_total": int(len(df)), "missing_fraction_per_channel": {c: float(1 - finite[:, i].mean()) for i, c in enumerate(CHANNELS)},
                  "missing_fraction_dst": float(dst.isna().mean()), "hours_all_channels_valid": int(finite.all(1).sum())}

    # ---- 2. VAE + AE on QUIET windows of the training period ---------------------------------------
    valid_x = finite.all(axis=1)
    Xf = np.nan_to_num(Xn, nan=0.0)
    vends = window_ends(valid_x, L)
    quiet = quiet_mask(dst.to_numpy(dtype="float64"), vc["quiet_dst"], L, H)
    tr_end_idx = np.where(masks["train"])[0].max()
    ends_tr = vends[(vends <= tr_end_idx - H) & masks["train"][vends] & quiet[vends]]
    ends_va = vends[masks["val"][vends] & quiet[vends]]
    ends_tr = ends_tr[:: vc["stride"]]
    if len(ends_tr) < 200 or len(ends_va) < 50:
        raise RuntimeError(f"Not enough quiet windows (train {len(ends_tr)}, val {len(ends_va)}). Relax vae.quiet_dst or widen the range.")
    log(f"quiet VAE windows: train {len(ends_tr):,}  val {len(ends_va):,}   (window={L} h, quiet = Dst > {vc['quiet_dst']} nT)")
    vkw = dict(epochs=vc["epochs"], batch_size=vc["batch_size"], lr=vc["lr"], beta=vc["beta"],
               anneal_epochs=vc["kl_anneal_epochs"], patience=vc["patience"], device=device, seed=seed, log=log)
    vae = SeqVAE(len(CHANNELS), L, vc["hidden"], vc["latent_dim"], variational=True)
    vae, vae_hist = train_autoencoder(vae, Xf, ends_tr, ends_va, name="vae", **vkw)
    ae = SeqVAE(len(CHANNELS), L, vc["hidden"], vc["latent_dim"], variational=False)
    ae, ae_hist = train_autoencoder(ae, Xf, ends_tr, ends_va, name="ae ", **vkw)

    # ---- 3. per-hour features -----------------------------------------------------------------------
    fz = Featurizer(vae, ae, L, S, device, CHANNELS.index("ey"))
    raw = fz.raw(Xn)
    fz.fit(raw, masks["train"])
    feats = fz.assemble(raw)
    cends = feats["cends"]
    rows = cends[lab_valid[cends]]
    tr_end = pd.Timestamp(cfg["split"]["train_end"]) + pd.Timedelta(days=1)
    va_end = pd.Timestamp(cfg["split"]["val_end"]) + pd.Timedelta(days=1)
    purge = pd.Timedelta(hours=H)
    t_rows = idx[rows]
    sel = {"train": rows[(t_rows <= tr_end - purge)], "val": rows[(t_rows > tr_end) & (t_rows <= va_end - purge)],
           "test": rows[t_rows > va_end]}
    ytr, yva, yte = (y_all[sel[k]] for k in ("train", "val", "test"))
    log(f"classifier rows train/val/test = {len(ytr):,}/{len(yva):,}/{len(yte):,}   positives = {ytr.sum()}/{yva.sum()}/{yte.sum()}")
    if ytr.sum() < 5 or len(yva) == 0 or len(yte) == 0:
        raise RuntimeError("Fewer than 5 positive training hours (or empty val/test) - widen the date range or relax storm.dst_threshold.")
    nan_report.update({"classifier_rows": {"train": len(ytr), "val": len(yva), "test": len(yte)},
                       "positives": {"train": int(ytr.sum()), "val": int(yva.sum()), "test": int(yte.sum())}})
    # train-vs-held-out reconstruction gap on quiet windows (is the VAE merely memorising its training windows?)
    qe_tr = raw["mse"][ends_tr]; qe_va = raw["mse"][ends_va]
    gap = {"mse_train_quiet": float(np.nanmean(qe_tr)), "mse_val_quiet": float(np.nanmean(qe_va))}
    log(f"VAE quiet reconstruction MSE: train {gap['mse_train_quiet']:.4f} vs held-out val {gap['mse_val_quiet']:.4f}")

    # ---- 4. classifiers -----------------------------------------------------------------------------
    clf_kw = dict(epochs=cc["epochs"], batch_size=cc["batch_size"], lr=cc["lr"], patience=cc["patience"], device=device,
                  pos_weight=cc["pos_weight"], log=log)
    models, seed_auc, clf_hist = {}, {}, {}
    probs_val, probs_test = {}, {}
    for name in GRU_MODELS:
        M = feats["mats"][name]
        seed_auc[name] = []
        for k in range(cc["n_seeds"]):
            m = GRUClassifier(M.shape[1], cc["hidden"], cc["layers"], cc["dropout"])
            m, h = train_classifier(m, M, sel["train"], ytr, sel["val"], yva, S, seed=seed + k, name=f"{name}#{k}", **clf_kw)
            pt = predict_proba(m, M, sel["test"], S, device)
            seed_auc[name].append({"seed": seed + k, "pr_auc": _safe(average_precision_score, yte, pt),
                                   "roc_auc": _safe(roc_auc_score, yte, pt)})
            if k == 0:
                models[name], clf_hist[name] = m, h
                probs_val[name] = predict_proba(m, M, sel["val"], S, device); probs_test[name] = pt
    for name in SCALAR_MODELS:
        A = feats["scalars"][name]
        lr = LogisticRegression(C=1.0, max_iter=500).fit(A[sel["train"]], ytr)
        models[name] = lr
        probs_val[name], probs_test[name] = lr.predict_proba(A[sel["val"]])[:, 1], lr.predict_proba(A[sel["test"]])[:, 1]

    # ---- 5. evaluation ------------------------------------------------------------------------------
    results, thresholds = {}, {}
    for name in ALL_MODELS:
        th = select_threshold(yva, probs_val[name], sc["threshold_policy"], sc["fbeta"], sc["max_pofd"])
        thresholds[name] = th
        results[name] = {"val": binary_metrics(yva, probs_val[name], th), "test": binary_metrics(yte, probs_test[name], th)}
    P = pd.DataFrame(probs_test, index=idx[sel["test"]])
    d = dst
    onsets = storm_onsets(d, sc["dst_threshold"])
    onsets = onsets[onsets > va_end]
    ev = event_table(onsets, d, P, thresholds, H, sc["extreme_threshold"])
    ev_summary = summarize_events(ev, ALL_MODELS)
    seed_summary = {n: {"pr_auc_mean": _nanstat(np.mean, [r["pr_auc"] for r in v]), "pr_auc_std": _nanstat(np.std, [r["pr_auc"] for r in v]),
                        "roc_auc_mean": _nanstat(np.mean, [r["roc_auc"] for r in v]), "n_seeds": len(v)} for n, v in seed_auc.items()}
    _print_table(log, results, ev_summary)

    # ---- 6. robustness to noisy / missing inputs ---------------------------------------------------
    rob = robustness_eval(cfg, fz, models, Xn, finite, sel["test"], yte, thresholds, device, S, L, seed)

    # ---- 7. artefacts for plots -------------------------------------------------------------------
    art = build_artifacts(cfg, df, idx, Xn, Xf, raw, feats, sel, y_all, fut_min, vae, ae, vae_hist, ae_hist, clf_hist, P, thresholds,
                          results, ev, ev_summary, onsets, masks, ends_tr, rob, seed_auc, device, mu_s, sd_s)

    # ---- 8. save -------------------------------------------------------------------------------------
    nan_report["nonfinite_values_fed_to_networks"] = 0         # assert_finite() raises otherwise
    summary = {"config": {"horizon_hours": H, "dst_threshold": sc["dst_threshold"], "onset_only": sc["onset_only"],
                          "vae": vc, "clf": cc, "source": cfg["data"]["source"], "split": cfg["split"]},
               "vae_quiet_reconstruction_gap": gap, "metrics": results, "events_test": ev_summary,
               "seed_variation": seed_summary, "robustness": rob, "nan_report": nan_report}
    (out / "metrics.json").write_text(json.dumps(_json_clean(summary), indent=2))
    ev.to_csv(out / "events_test.csv", index=False)
    pred = P.copy(); pred["dst"] = d.reindex(P.index); pred["label"] = y_s.reindex(P.index)
    pred["recon_mse"] = raw["mse"][sel["test"]]; pred["kl"] = raw["kl"][sel["test"]]
    pred.to_csv(out / "predictions_test.csv")
    torch.save({"vae": vae.state_dict(), "ae": ae.state_dict(), "scaler_mu": mu_s, "scaler_sd": sd_s, "channels": CHANNELS,
                "vf_mu": fz.vf_mu, "vf_sd": fz.vf_sd, "config": _json_clean({k: v for k, v in cfg.items() if k != "output_dir"})},
               out / "vae_models.pt")
    try:
        from .vae_plots import make_all_plots
        make_all_plots(cfg, art, log)
    except Exception as e:                       # plotting must never kill a finished training run
        import traceback; traceback.print_exc()
        log(f"!! plotting failed: {e}")
    log(f"Done. Results in {out}/ (metrics.json, events_test.csv, predictions_test.csv, figures/)")
    return summary, art


def _safe(fn, y, p):
    return float(fn(y, p)) if 0 < y.sum() < len(y) else None


def _nanstat(fn, xs):
    xs = [x for x in xs if x is not None]
    return float(fn(xs)) if xs else None


def _print_table(log, results, ev):
    log("\nmodel               PR-AUC ROC-AUC  recall  prec.   POFD    TSS   Brier  event-recall")
    er = ev.get("all_storms", {})
    for n, r in results.items():
        t = r["test"]; f = lambda v, w=6, p=3: f"{v:{w}.{p}f}" if v is not None else " n/a".rjust(w)
        e = er.get(n, {}).get("event_recall")
        log(f"{n:18s} {f(t['pr_auc'])} {f(t['roc_auc'])} {f(t['recall'])} {f(t['precision'])} {f(t['false_alarm_rate_pofd'], 6, 4)} "
            f"{f(t['tss'])} {f(t['brier'], 6, 4)}  {f(e) if e is not None else ' n/a'}")


def robustness_eval(cfg, fz, models, Xn, finite, rows_test, yte, thresholds, device, S, L, seed):
    rc = cfg["robustness"]
    start = max(0, int(rows_test.min()) - (L + S + 2))
    Xs, fs = Xn[start:], finite[start:]
    rs = rows_test - start
    rng = np.random.default_rng(seed + 123)
    res = {"noise": {}, "dropout": {}}
    plan = [("noise", s, dict(noise=s)) for s in rc["noise_levels"]] + [("dropout", p, dict(drop=p)) for p in rc["dropout_rates"]]
    for kind, level, kw in plan:
        Xc = corrupt(Xs, fs, rng, max_gap=cfg["data"].get("max_gap_hours", 3), **kw)
        feats = fz.assemble(fz.raw(Xc))
        present = np.isin(rs, feats["cends"])
        entry = {}
        for name in ALL_MODELS:
            if name in GRU_MODELS:
                p = predict_proba(models[name], feats["mats"][name], rs[present], S, device)
            else:
                p = models[name].predict_proba(feats["scalars"][name][rs[present]])[:, 1]
            m = binary_metrics(yte[present], p, thresholds[name])
            entry[name] = {"pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"], "recall": m["recall"],
                           "false_alarm_rate_pofd": m["false_alarm_rate_pofd"], "brier": m["brier"]}
        res[kind][str(level)] = entry
    return res


def build_artifacts(cfg, df, idx, Xn, Xf, raw, feats, sel, y_all, fut_min, vae, ae, vae_hist, ae_hist, clf_hist, P, thresholds,
                    results, ev, ev_summary, onsets, masks, ends_tr, rob, seed_auc, device, mu_s, sd_s):
    L, zd = cfg["vae"]["window"], cfg["vae"]["latent_dim"]
    rt = sel["test"]
    rng = np.random.default_rng(0)
    art = dict(df=df, idx=idx, channels=CHANNELS, vae_hist=vae_hist, ae_hist=ae_hist, clf_hist=clf_hist, probs=P,
               thresholds=thresholds, results=results, events=ev, events_summary=ev_summary, onsets=onsets,
               split=cfg["split"], storm=cfg["storm"], robustness=rob, seed_auc=seed_auc, L=L, zdim=zd,
               mse=pd.Series(raw["mse"], index=idx), kl=pd.Series(raw["kl"], index=idx),
               test_rows=rt, y_test=y_all[rt], mu_test=raw["mu"][rt], mse_test=raw["mse"][rt], kl_test=raw["kl"][rt],
               dst_test=df["dst"].to_numpy()[rt], time_test=idx[rt])
    # gray reference cloud: quiet training windows
    q = ends_tr[rng.permutation(len(ends_tr))[:3000]]
    art["mu_train_quiet"] = raw["mu"][q]
    # window-mean physics for latent <-> physical correlation
    take = rt[rng.permutation(len(rt))[:min(len(rt), 20000)]]
    W = gather(Xf, take, L)
    art["win_mean"] = pd.DataFrame(W.mean(axis=1), columns=CHANNELS)
    art["win_mu"] = raw["mu"][take]
    # reconstruction examples (normalised units)
    y_t, mse_t, d_t = art["y_test"], art["mse_test"], art["dst_test"]
    quiet_i = np.where((y_t == 0) & (d_t > -20))[0]
    storm_i = np.where(y_t == 1)[0]
    pick = []
    if len(quiet_i):
        pick += [quiet_i[len(quiet_i) // 3], quiet_i[2 * len(quiet_i) // 3]]
    if len(storm_i):
        order = storm_i[np.argsort(mse_t[storm_i])]
        pick += [order[len(order) // 2], order[-1]]
    ex_end = rt[pick] if pick else np.zeros(0, int)
    wins = gather(Xf, ex_end, L) if len(ex_end) else np.zeros((0, L, len(CHANNELS)), "float32")
    rec, _ = reconstruct(vae, wins, device) if len(wins) else (wins, None)
    art["examples"] = {"orig": wins, "recon": rec, "labels": ["quiet", "quiet", "pre-storm (typical)", "pre-storm (most anomalous)"][:len(pick)] if len(quiet_i) >= 1 and len(storm_i) >= 1
                       else ["window"] * len(pick), "times": idx[ex_end] if len(ex_end) else [], "y": y_all[ex_end] if len(ex_end) else []}
    # latent traversal along the two highest-variance latent dimensions
    mu_all = raw["mu"][np.isfinite(raw["mu"]).all(1)]
    if len(mu_all) > 10:
        dims = np.argsort(mu_all.std(0))[::-1][:2]
        alphas = np.linspace(-3, 3, 7)
        base = np.zeros(zd)
        dec = []
        for k in dims:
            Z = np.tile(base, (len(alphas), 1)); Z[:, k] = alphas
            dec.append(decode_latent(vae, Z, device))
        art["traversal"] = {"dims": dims.tolist(), "alphas": alphas, "decoded": dec}
    return art
